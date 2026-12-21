"""Calibrate clip-specific within-bin pixel budgets using a fixed residual quantile."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from experiment import index_files, rows_at
from prepare import WEIGHT_SHA, dump, sha
from video import decode, normalize, predict, pretrained
from within_bin import (STAGES, UNOBSERVED, cutoff, masks_at, metrics, motion_weights, save_trace,
                        score_bounds, score_suffix, unit_mass)
from within_bin_pixel import predict_stages


DEVELOPMENT_GRID = np.arange(5, STAGES + 1, 5)
PIXEL_SIGMA = (0.65, 8.0, 8.0)
MOTION_SHARE = 0.25
RIDGE_PENALTY = 5.0


def clip_ranking(model, frames, device):
    x = normalize(frames).to(device).requires_grad_(True)
    logits = model(x[None])[0]
    original = int(logits.argmax())
    top = logits.topk(2).values
    rivals = torch.cat((logits[:original], logits[original + 1:]))
    contrast = logits[original] - torch.logsumexp(rivals, dim=0)
    gradient, = torch.autograd.grad(contrast, x)
    contribution = (gradient * x).detach().reshape(8, 2, 3, *frames.shape[1:3]).sum((1, 2))
    positive = contribution.clamp_min(0).cpu().numpy()
    strength = float(contribution.detach().abs().sum())
    features = [float((top[0] - top[1]).detach()), float(contrast.detach()), float(np.log1p(strength))]
    features.append(float(positive.max(axis=(1, 2)).sum() / max(float(positive.sum()), 1e-8)))
    score = (1 - MOTION_SHARE) * unit_mass(positive) + MOTION_SHARE * unit_mass(motion_weights(frames, 1))
    scores = gaussian_filter(score, sigma=PIXEL_SIGMA, mode="nearest").reshape(8, -1)
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty(order.shape, dtype=np.int32)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
    return x.detach(), original, ranks.reshape(positive.shape), features


def budget_features(features, centers, scales):
    standardized = np.clip((features - centers) / scales, -3.0, 3.0)
    gap = standardized[:, 0]
    confidence = standardized[:, 1]
    return np.column_stack((np.ones(len(features)), standardized, np.maximum(confidence, 0) ** 2,
                            np.minimum(confidence, 0) ** 2, np.minimum(gap, 0) ** 2))


def fit_budget(features, targets):
    centers = features.mean(axis=0)
    scales = np.maximum(features.std(axis=0), 0.05)
    design = budget_features(features, centers, scales)
    penalty = np.diag([0.0, *([RIDGE_PENALTY] * (design.shape[1] - 1))])
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
    return {"centers": centers.tolist(), "scales": scales.tolist(), "coefficients": coefficients.tolist()}


def budget(model, features, original, known_labels):
    row = np.array([[*features, original in known_labels]])
    design = budget_features(row, model["centers"], model["scales"])
    prediction = float(design[0] @ model["coefficients"])
    return int(np.clip(np.rint(prediction), 1, STAGES))


def summarize(clips, q):
    hits = sum(p["hit"] for p in clips)
    areas = [p["volume"] for p in clips]
    return dict(q=q, n=len(clips), matches=hits, hit=hits / len(clips), volume=float(np.mean(areas)),
                stage_range=[min(p["stage"] for p in clips), max(p["stage"] for p in clips)], spatial_block_size=1)


def evaluate_clip(model, x, ranks, original, stage, video_hash, base):
    mask = masks_at(ranks, np.array([stage]))[0]
    prediction = original if stage == STAGES else predict(model, x, mask[None])[0]
    return mask, dict(metrics(mask, prediction == original), pred=prediction, y=original, video_hash=video_hash,
                      stage=stage, predicted_budget=base)


def develop(model, ids, files, options):
    known_labels = sorted({int(row["label"]) for row in rows_at(options.split, "dev")})
    traces = []
    for index, uid in enumerate(ids, 1):
        path = options.out / "development" / f"{uid}.json"
        video_hash = sha(files[uid])
        reuse = options.reuse_development / "development" / f"{uid}.json" if options.reuse_development else path
        source = path if path.is_file() else reuse
        if source.is_file():
            row = json.loads(source.read_text(encoding="utf-8"))
            if row["video_hash"] != video_hash:
                raise ValueError(f"Development clip {uid} changed")
            if source != path:
                dump(path, row)
        else:
            frames = decode(files[uid])
            x, original, ranks, features = clip_ranking(model, frames, options.device)
            dr = torch.as_tensor(ranks, device=x.device)
            predicted = np.array([*predict_stages(model, x, dr, DEVELOPMENT_GRID[:-1], options.batch), original])
            failures = DEVELOPMENT_GRID[predicted != original]
            target = int(failures[-1]) + 5 if failures.size else 5
            row = dict(id=uid, y=original, features=features, target=target, predictions=predicted.tolist(),
                       video_hash=video_hash)
            dump(path, row)
        traces.append(row)
        print(f"development {index}/{len(ids)} {uid} stable at {row['target']}", flush=True)

    features = np.asarray([[*t["features"], t["y"] in known_labels] for t in traces])
    targets = np.asarray([t["target"] for t in traces])
    included = np.arange(len(ids))
    held_out = np.array([budget(fit_budget(features[included != i], targets[included != i]),
                                traces[i]["features"], traces[i]["y"], known_labels)
                         for i in included])
    offset = cutoff(targets - held_out)
    stages = np.clip(held_out + offset, 1, STAGES)
    result = dict(model=fit_budget(features, targets), known_labels=known_labels, development_offset=offset,
                  developmental_fixed_q=cutoff(targets), estimated_mean_budget=float(np.mean(stages)),
                  protected=int(np.sum(stages >= targets)), target_summary=np.percentile(targets, [0, 25, 50, 75, 100]).tolist())
    dump(options.out / "budget.json", result)
    selected = ("107908", "207720", "128813")
    print(json.dumps(result, indent=2), flush=True)
    for i, row in enumerate(traces):
        uid = row["id"]
        if uid not in selected:
            continue
        x, original, ranks, _ = clip_ranking(model, decode(files[uid]), options.device)
        mask, outcome = evaluate_clip(model, x, ranks, original, int(stages[i]), row["video_hash"], int(held_out[i]))
        path = options.out / "preview_masks"
        path.mkdir(exist_ok=True)
        save_trace(path / f"{uid}.npz", mask=mask)
        dump(path / f"{uid}.json", outcome)


def calibrate(model, ids, files, configuration, options):
    states, hashes = {}, {uid: sha(files[uid]) for uid in ids}
    for slack in (7, 17, 32, 60, 200):
        for index, uid in enumerate(ids, 1):
            if uid in states:
                original, frames, ranks, base, prior = states[uid]
                lo, hi = score_bounds(prior, original, 1)
                if lo == hi:
                    continue
                x = normalize(frames).to(options.device)
            else:
                frames = decode(files[uid])
                x, original, ranks, features = clip_ranking(model, frames, options.device)
                base = budget(configuration["model"], features, original, configuration["known_labels"])
                prior = None
            minimum = int(np.clip(base + configuration["development_offset"] - slack, 1, STAGES - 1))
            dr = torch.as_tensor(ranks, device=x.device)
            predictions = score_suffix(lambda s: predict_stages(model, x, dr, s, options.batch),
                                       original, options.batch, minimum_stage=minimum, prior=prior, steps=(1,))
            states[uid] = original, frames, ranks, base, predictions
            print(f"calibration slack {slack}: {index}/{len(ids)} {uid}", flush=True)
        bounds = {uid: [s - base for s in score_bounds(path, original, 1)]
                  for uid, (original, _, _, base, path) in states.items()}
        lo, hi = (cutoff([v[j] for v in bounds.values()]) for j in (0, 1))
        print(f"residual cutoff bounds {lo}, {hi}", flush=True)
        if lo == hi:
            result = dict(q=lo, score_bounds=bounds, video_hashes=hashes)
            dump(options.out / "calibration.json", result)
            return result
    raise ValueError("Could not resolve the calibration quantile")


def test(model, ids, files, configuration, options):
    cal_file = options.out / "calibration.json"
    cal_rows = rows_at(options.split, "cal")
    if cal_file.is_file():
        cal_result = json.loads(cal_file.read_text(encoding="utf-8"))
        if cal_result["video_hashes"] != {r["id"]: sha(files[r["id"]]) for r in cal_rows}:
            raise ValueError("Calibration file contents changed")
    else:
        cal_result = calibrate(model, [r["id"] for r in cal_rows], files, configuration, options)
    q = cal_result["q"]
    predictions = []
    out_masks = options.out / "pixels"
    out_masks.mkdir(exist_ok=True)
    for index, uid in enumerate(ids, 1):
        path = options.out / "evaluations" / f"{uid}.json"
        mask_path = out_masks / f"{uid}.npz"
        video_hash = sha(files[uid])
        if path.is_file() and mask_path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["video_hash"] != video_hash or record["q"] != q:
                raise ValueError(f"Test inputs changed for {uid}")
        else:
            x, original, ranks, features = clip_ranking(model, decode(files[uid]), options.device)
            base = budget(configuration["model"], features, original, configuration["known_labels"])
            stage = int(np.clip(base + q, 1, STAGES))
            mask, record = evaluate_clip(model, x, ranks, original, stage, video_hash, base)
            record["q"] = q
            save_trace(mask_path, mask=mask)
            dump(path, record)
        predictions.append(record)
        print(f"test {index}/{len(ids)} {uid}: stage {record['stage']}, matched {record['hit']}", flush=True)
    result = summarize(predictions, q)
    dump(options.out / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("--split", type=Path, default=Path("official"))
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--weights", type=Path, default=Path("pytorch_model.bin"))
    parser.add_argument("--out", type=Path, default=Path("runs/within-bin-adaptive"))
    parser.add_argument("--reuse-development", type=Path,
                        help="Reuse development traces from the same pixel ranking and budget grid.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=16)
    options = parser.parse_args()
    if options.batch < 1:
        parser.error("Batch size must be positive")
    groups = ("dev",) if options.stage == "dev" else ("cal", "test")
    rows = [row for group in groups for row in rows_at(options.split, group)]
    files = index_files(options.videos, rows)
    if len(files) != len(rows):
        parser.error("Missing clips")
    options.out.mkdir(parents=True, exist_ok=True)
    modules = ("within_bin_adaptive.py", "within_bin_pixel.py", "within_bin.py", "video.py", "core.py")
    protocol = dict(code={name: sha(Path(__file__).with_name(name)) for name in modules},
                    split=sha(options.split / "split.csv"), weights=WEIGHT_SHA,
                    device=options.device, batch=options.batch, torch=torch.__version__)
    lock = options.out / "protocol.json"
    if lock.is_file() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        parser.error("Configuration changed. Use a fresh output directory.")
    dump(lock, protocol)
    model = pretrained(options.weights, options.device)
    ids = [r["id"] for r in rows if r["split"] == options.stage]
    if options.stage == "dev":
        develop(model, ids, files, options)
    else:
        configuration = json.loads((options.out / "budget.json").read_text(encoding="utf-8"))
        test(model, ids, files, configuration, options)


if __name__ == "__main__":
    main()
