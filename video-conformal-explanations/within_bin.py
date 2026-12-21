"""Evaluate one coherent within-bin explanation rule at a common agreement target."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from core import FRAME_SIZE, TIME_BINS, geometry
from experiment import index_files, rows_at
from prepare import WEIGHT_SHA, dump, sha, table
from video import attribute, decode, normalize, predict, pretrained


BLOCK_SIZE = 16
STAGES = 100
COARSE_STEP = 5
ALPHA = 0.05
MASK_SIGMA = (0.65, 1.05, 1.05)
MOTION_SHARE = 0.70
RANDOM_SEED = 73491
REPEAT_SEEDS = tuple(range(2027, 2037))
UNOBSERVED = -1


def unit_mass(values):
    values = np.asarray(values, dtype=np.float64)
    total = values.sum(axis=(1, 2), keepdims=True)
    return np.divide(values, total, out=np.zeros_like(values), where=total > 0)


def motion_weights(frames, block_size=BLOCK_SIZE):
    """Local frame differences after subtracting the spatial median change."""
    difference = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=3)
    side = FRAME_SIZE // block_size
    cells = difference.reshape(len(difference), side, block_size, side, block_size).mean(axis=(2, 4))
    pad = np.pad(cells, ((1, 1), (0, 0), (0, 0)), mode="edge")
    motion = (pad[:-2:2] + 2 * pad[1:-1:2] + pad[2::2]) / 4
    return np.maximum(motion - np.median(motion, axis=(1, 2), keepdims=True), 0)


def candidate_ranks(weights, frames):
    """Rank cells within each bin using local motion and model attribution."""
    block_size = FRAME_SIZE // weights.shape[-1]
    score = (1 - MOTION_SHARE) * unit_mass(weights) + MOTION_SHARE * unit_mass(motion_weights(frames, block_size))
    temporal_sigma, row_sigma, col_sigma = MASK_SIGMA
    scale = BLOCK_SIZE / block_size
    sigma = temporal_sigma, row_sigma * scale, col_sigma * scale
    smoothed = gaussian_filter(score, sigma=sigma, mode="nearest").reshape(TIME_BINS, -1)
    order = np.argsort(-smoothed, axis=1, kind="stable")
    ranks = np.empty(order.shape, dtype=np.int32)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
    return ranks.reshape(weights.shape)


def masks_at(ranks, stages):
    cells = ranks.shape[-1] * ranks.shape[-2]
    counts = (stages * cells + STAGES - 1) // STAGES
    return ranks[None] < counts[:, None, None, None]


def candidate_masks(weights, frames):
    return masks_at(candidate_ranks(weights, frames), np.arange(1, STAGES + 1))


def matched_masks(weights, selected, clip_id):
    """Use the same retained block count in every bin of each control mask."""
    counts = selected.sum(axis=(2, 3), keepdims=False)[:, :, None]
    shape = selected.shape
    raw_order = np.argsort(-weights.reshape(TIME_BINS, -1), axis=1, kind="stable")
    cells = raw_order.shape[1]
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, int(clip_id)]))
    random_order = np.stack([rng.permutation(cells) for _ in range(TIME_BINS)])
    raw_rank = np.argsort(raw_order, axis=1)
    random_rank = np.argsort(random_order, axis=1)
    return {
        "raw_matched": (raw_rank[None] < counts).reshape(shape),
        "random_matched": (random_rank[None] < counts).reshape(shape),
    }


def score_bounds(path, y, step):
    grid = np.arange(step, STAGES + 1, step)
    observed = grid[path[grid - 1] != UNOBSERVED]
    failures = observed[path[observed - 1] != y]
    if failures.size:
        exact = int(failures[-1]) + step
        return exact, exact
    return step, int(observed[0])


def score_suffix(infer, y, batch, minimum_stage=1, prior=None, steps=(1, COARSE_STEP)):
    """Evaluate from the full input down until both exact last failures are known."""
    path = np.full(STAGES, UNOBSERVED, dtype=np.int16) if prior is None else prior.copy()
    path[-1] = y
    pending = np.arange(STAGES - 1, minimum_stage - 1, -1)
    pending = pending[path[pending - 1] == UNOBSERVED]
    for start in range(0, len(pending), batch):
        if all(low == high for low, high in (score_bounds(path, y, step) for step in steps)):
            break
        stages = pending[start:start + batch]
        path[stages - 1] = infer(stages)
    return path


def cutoff(scores, corrected=True, *, target=1 - ALPHA):
    scores = np.sort(np.asarray(scores))
    n = len(scores)
    k = math.ceil((n + int(corrected)) * target)
    return int(scores[k - 1]) if k <= n else STAGES


def metrics(mask, hit):
    values = geometry(mask)
    intersection = np.logical_and(mask[:-1], mask[1:]).sum((1, 2))
    union = np.logical_or(mask[:-1], mask[1:]).sum((1, 2))
    return {
        "hit": bool(hit),
        "volume": values["volume"],
        "full": values["full"],
        "components": values["components"],
        "adjacent_iou": float(np.mean(intersection / union)),
    }


def splits(rows):
    original_cal = [r["id"] for r in rows if r["split"] == "cal"]
    original_test = [r["id"] for r in rows if r["split"] == "test"]
    yield "original", original_cal, original_test
    pool = sorted(original_cal + original_test, key=int)
    for seed in REPEAT_SEEDS:
        ids = np.random.default_rng(seed).permutation(pool).tolist()
        yield str(seed), ids[:len(original_cal)], ids[len(original_cal):]


def policies(scores, dev, calibration):
    fine = [scores[uid]["fine"] for uid in calibration]
    coarse = [scores[uid]["coarse"] for uid in calibration]
    q = cutoff(fine)
    return {
        "within_bin_conformal_1pct": ("within_bin", q),
        "within_bin_conformal_5pct": ("within_bin", cutoff(coarse)),
        "within_bin_empirical_quantile": ("within_bin", cutoff(fine, corrected=False)),
        "within_bin_fixed_from_development": (
            "within_bin", cutoff([scores[uid]["fine"] for uid in dev], corrected=False)
        ),
        "raw_rank_same_volume": ("raw_matched", q),
        "random_rank_same_volume": ("random_matched", q),
    }


def cached_trace(path):
    with np.load(path) as data:
        return {key: data[key].copy() for key in data.files}


def save_trace(path, **arrays):
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temporary.replace(path)


def inference(model, x, masks_to_run, batch):
    packed = np.packbits(masks_to_run.reshape(len(masks_to_run), -1), axis=1)
    _, which, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
    predictions = np.asarray(predict(model, x, masks_to_run[which], batch=batch))
    return predictions[inverse]


def trace(args, rows, files):
    model = pretrained(args.weights, args.device)
    folder = args.out / "traces"
    folder.mkdir(exist_ok=True)
    selected = [r for r in rows if r["split"] == "dev"] if args.development_only else rows
    for index, row in enumerate(selected, 1):
        uid = row["id"]
        path = folder / f"{uid}.npz"
        previous = cached_trace(path) if path.is_file() else None
        video_hash = sha(files[uid])
        if previous is not None and str(previous["video_hash"]) != video_hash:
            raise ValueError(f"Clip {uid} changed after tracing")
        if previous is None or int(previous["minimum_stage"]) > args.minimum_stage:
            frames = decode(files[uid])
            x = normalize(frames).to(args.device)
            if previous is None:
                y, weights, _ = attribute(model, x, spatial_block_size=BLOCK_SIZE)
            else:
                y, weights = int(previous["y"]), previous["weights"]
            bank = candidate_masks(weights, frames)
            prior = None if previous is None else previous["predictions"]
            predictions = score_suffix(
                lambda j: inference(model, x, bank[j - 1], args.batch), y, args.batch,
                minimum_stage=args.minimum_stage, prior=prior,
            )
            fine, fine_upper = score_bounds(predictions, y, 1)
            coarse, coarse_upper = score_bounds(predictions, y, COARSE_STEP)
            save_trace(path, weights=weights, y=y, predictions=predictions,
                       fine=fine, coarse=coarse, fine_upper=fine_upper, coarse_upper=coarse_upper,
                       minimum_stage=args.minimum_stage, video_hash=video_hash)
        print(f"trace {index}/{len(selected)} {uid}", flush=True)


def evaluate(args, rows, files):
    folder = args.out / "traces"
    scores, upper = {}, {}
    dev = [r["id"] for r in rows if r["split"] == "dev"]
    for row in rows:
        uid = row["id"]
        with np.load(folder / f"{uid}.npz") as data:
            scores[uid] = {name: int(data[name]) for name in ("fine", "coarse")}
            upper[uid] = {name: int(data[f"{name}_upper"]) for name in ("fine", "coarse")}
    by_split = {}
    queries = {}
    for tag, calibration, evaluation in splits(rows):
        planned = policies(scores, dev, calibration)
        if planned != policies(upper, dev, calibration):
            raise ValueError(f"Unresolved quantiles in split {tag}. Rerun trace with a lower --minimum-stage.")
        by_split[tag] = {"queries": planned, "evaluation": evaluation}
        for uid in evaluation:
            queries.setdefault(uid, set()).update(planned.values())
    results = {}
    model = pretrained(args.weights, args.device)
    directory = args.out / "evaluations"
    directory.mkdir(exist_ok=True)
    for index, (uid, cases) in enumerate(queries.items(), 1):
        path = directory / f"{uid}.json"
        data = cached_trace(folder / f"{uid}.npz")
        if str(data["video_hash"]) != sha(files[uid]):
            raise ValueError(f"Clip {uid} changed after tracing")
        frames = decode(files[uid])
        bank = candidate_masks(data["weights"], frames)
        levels = np.array(sorted({level for _, level in cases}))
        selected = bank[levels - 1]
        bases = {"within_bin": selected, **matched_masks(data["weights"], selected, uid)}
        wanted = sorted(cases)
        names = [f"{mode}:{level}" for mode, level in wanted]
        if path.exists():
            results[uid] = json.loads(path.read_text(encoding="utf-8"))
            if set(results[uid]) != set(names):
                raise ValueError(f"Changed evaluation queries for {uid}")
            continue
        masks_now = [bases[mode][int(np.searchsorted(levels, level))] for mode, level in wanted]
        y = int(data["y"])
        predictions = np.asarray([
            int(data["predictions"][level - 1]) if mode == "within_bin"
            else (y if level == STAGES else UNOBSERVED)
            for mode, level in wanted
        ])
        missing = np.flatnonzero(predictions == UNOBSERVED)
        if missing.size:
            x = normalize(frames).to(args.device)
            predicted = inference(model, x, np.stack([masks_now[i] for i in missing]), args.batch)
            predictions[missing] = predicted
        for mode, level in (pair for pair in wanted if pair[0] == "within_bin"):
            if level >= upper[uid]["fine"]:
                assert predictions[wanted.index((mode, level))] == y
        results[uid] = {
            name: dict(metrics(mask, pred == y), pred=int(pred), y=y)
            for name, mask, pred in zip(names, masks_now, predictions)
        }
        dump(path, results[uid])
        print(f"evaluate {index}/{len(queries)} {uid}", flush=True)
    summarize(args.out, by_split, results)


def summarize(out, by_split, results):
    rows = []
    tracked = ("hit", "volume", "full", "components", "adjacent_iou")
    for tag, split in by_split.items():
        for policy, (mode, stage) in split["queries"].items():
            selected = [results[uid][f"{mode}:{stage}"] for uid in split["evaluation"]]
            rows.append(dict(split=tag, policy=policy, q=stage, n=len(selected),
                             **{key: float(np.mean([r[key] for r in selected])) for key in tracked}))
    table(out / "splits.csv", rows)
    aggregate = {}
    for policy in by_split["original"]["queries"]:
        selected = [r for r in rows if r["policy"] == policy]
        aggregate[policy] = {
            "original": selected[0],
            "observed_target_met": sum(r["hit"] >= (1 - ALPHA) for r in selected),
            **{key: {name: float(fn([r[key] for r in selected]))
                     for name, fn in (("mean", np.mean), ("min", min), ("max", max))}
               for key in (*tracked, "q")},
        }
    dump(out / "summary.json", {"n_splits": len(by_split), "policies": aggregate})
    print(json.dumps(aggregate, indent=2), flush=True)


def check_settings(args):
    args.out.mkdir(exist_ok=True, parents=True)
    files = ("within_bin.py", "core.py", "video.py")
    protocol = {
        "code": {name: sha(Path(__file__).with_name(name)) for name in files},
        "split": sha(args.split / "split.csv"),
        "weights": WEIGHT_SHA,
        "device": args.device,
        "batch": args.batch,
        "torch": torch.__version__,
    }
    lock = args.out / "protocol.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Changed configuration. Use a fresh output folder.")
    dump(lock, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("trace", "evaluate"))
    parser.add_argument("--split", type=Path, default=Path("official"))
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--weights", type=Path, default=Path("pytorch_model.bin"))
    parser.add_argument("--out", type=Path, default=Path("runs/within-bin"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--minimum-stage", type=int, default=1, choices=range(1, STAGES),
                        metavar="N", help="Stop each trace at N; evaluate only when both score bounds give the same cutoffs.")
    args = parser.parse_args()
    if args.batch < 1 or (args.development_only and args.stage != "trace"):
        parser.error("Use a positive batch size. --development-only applies to trace.")
    rows = [r for group in ("dev", "cal", "test") for r in rows_at(args.split, group)]
    files = index_files(args.videos, rows)
    required = [r for r in rows if not args.development_only or r["split"] == "dev"]
    missing = [r["id"] for r in required if r["id"] not in files]
    if missing:
        parser.error(f"Missing {len(missing)} clips. First IDs: {', '.join(missing[:5])}")
    check_settings(args)
    (trace if args.stage == "trace" else evaluate)(args, rows, files)


if __name__ == "__main__":
    main()
