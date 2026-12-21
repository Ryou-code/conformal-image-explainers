"""Calibrate a difficulty-scaled residual for continuous within-bin pixel budgets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment import index_files, rows_at
from prepare import WEIGHT_SHA, dump, sha
from video import decode, normalize, pretrained
from within_bin import STAGES, UNOBSERVED, cutoff, save_trace, score_bounds, score_suffix
from within_bin_adaptive import budget, clip_ranking, evaluate_clip, fit_budget, summarize
from within_bin_pixel import predict_stages


def scale(base):
    return (max(20, base) / 40) ** 1.4


def score(residual, base):
    return int(np.ceil(residual / scale(base) - 1e-10))


def stage_for(base, q):
    return int(np.clip(np.floor(base + q * scale(base) + 1e-10), 1, STAGES))


def develop(model, rows, files, reference, options):
    known = reference["known_labels"]
    old = options.reference / "development"
    original_rows = [json.loads((old / f"{r['id']}.json").read_text(encoding="utf-8")) for r in rows]
    features = np.asarray([[*r["features"], r["y"] in known] for r in original_rows])
    targets = np.asarray([r["target"] for r in original_rows])
    indices = np.arange(len(rows))
    bases = [budget(fit_budget(features[indices != i], targets[indices != i]), row["features"], row["y"], known)
             for i, row in enumerate(original_rows)]
    threshold = cutoff([score(t - b, b) for t, b in zip(targets, bases)], target=options.target)
    stages = [stage_for(b, threshold) for b in bases]
    result = dict(q=threshold, n=len(rows), mean_stage=float(np.mean(stages)), protected=int(sum(stages >= targets)))
    dump(options.out / "development.json", result)
    print(json.dumps(result, indent=2), flush=True)
    folder = options.out / "preview_masks"
    folder.mkdir(exist_ok=True)
    for row, base, stage in zip(original_rows, bases, stages):
        uid = row["id"]
        if uid not in ("107908", "207720", "128813"):
            continue
        if row["video_hash"] != sha(files[uid]):
            raise ValueError(f"Development video changed for {uid}")
        x, original, ranks, _ = clip_ranking(model, decode(files[uid]), options.device)
        mask, outcome = evaluate_clip(model, x, ranks, original, stage, row["video_hash"], base)
        save_trace(folder / f"{uid}.npz", mask=mask)
        dump(folder / f"{uid}.json", outcome)


def calibrate(model, rows, files, configuration, options):
    old = json.loads((options.reference / "calibration.json").read_text(encoding="utf-8"))
    hashes = {r["id"]: sha(files[r["id"]]) for r in rows}
    if old["video_hashes"] != hashes:
        raise ValueError("Reference calibration video contents changed")
    states, known = {}, {}
    for index, row in enumerate(rows, 1):
        uid = row["id"]
        frames = decode(files[uid])
        _, original, ranks, features = clip_ranking(model, frames, options.device)
        base = budget(configuration["model"], features, original, configuration["known_labels"])
        lo, hi = (base + v for v in old["score_bounds"][uid])
        if not 1 <= lo <= hi <= STAGES:
            raise ValueError(f"Reference score is invalid for {uid}")
        if lo == hi:
            known[uid] = (score(lo - base, base),) * 2
        else:
            prior = np.full(STAGES, UNOBSERVED, dtype=np.int16)
            prior[hi - 1:] = original
            states[uid] = (frames, original, ranks, base, prior)
        print(f"read calibration features {index}/{len(rows)} {uid}", flush=True)

    while True:
        bounds = {**known, **{uid: tuple(score(s - base, base) for s in score_bounds(path, y, 1))
                            for uid, (_, y, _, base, path) in states.items()}}
        low, high = (cutoff([p[i] for p in bounds.values()], target=options.target) for i in (0, 1))
        print(f"scaled cutoff bounds {low}, {high}", flush=True)
        if low == high:
            result = dict(q=low, nominal=options.target, score_bounds=bounds, video_hashes=hashes)
            dump(options.out / "calibration.json", result)
            return result
        middle = (low + high) // 2
        need = [uid for uid, (lo, hi) in bounds.items() if lo <= middle < hi]
        for index, uid in enumerate(need, 1):
            frames, original, ranks, base, prior = states[uid]
            x = normalize(frames).to(options.device)
            dr = torch.as_tensor(ranks, device=x.device)
            updated = score_suffix(lambda stages: predict_stages(model, x, dr, stages, options.batch),
                                   original, options.batch, minimum_stage=stage_for(base, middle),
                                   prior=prior, steps=(1,))
            states[uid] = (frames, original, ranks, base, updated)
            print(f"complete calibration probe {middle}: {index}/{len(need)} {uid}", flush=True)


def test(model, rows, cal, files, configuration, options):
    path = options.out / "calibration.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else calibrate(model, cal, files, configuration, options)
    if result["video_hashes"] != {r["id"]: sha(files[r["id"]]) for r in cal}:
        raise ValueError("Calibration video contents changed")
    q = result["q"]
    masks = options.out / "pixels"
    masks.mkdir(exist_ok=True)
    outcomes = []
    for i, row in enumerate(rows, 1):
        uid = row["id"]
        path = options.out / "evaluations" / f"{uid}.json"
        pixel_path = masks / f"{uid}.npz"
        video_hash = sha(files[uid])
        if path.is_file() and pixel_path.is_file():
            outcome = json.loads(path.read_text(encoding="utf-8"))
            if outcome["video_hash"] != video_hash or outcome["q"] != q:
                raise ValueError(f"Inputs changed for {uid}")
        else:
            x, original, ranks, features = clip_ranking(model, decode(files[uid]), options.device)
            base = budget(configuration["model"], features, original, configuration["known_labels"])
            stage = stage_for(base, q)
            mask, outcome = evaluate_clip(model, x, ranks, original, stage, video_hash, base)
            outcome["q"] = q
            save_trace(pixel_path, mask=mask)
            dump(path, outcome)
        outcomes.append(outcome)
        print(f"test {i}/{len(rows)} {uid}: stage {outcome['stage']}, matched {outcome['hit']}", flush=True)
    result = summarize(outcomes, q)
    result["nominal"] = options.target
    result["full"] = sum(r["stage"] == 100 for r in outcomes)
    result["median_stage"] = float(np.median([r["stage"] for r in outcomes]))
    dump(options.out / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("--reference", type=Path, default=Path("runs/within-bin-adaptive-calibrated"))
    parser.add_argument("--split", type=Path, default=Path("official"))
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--weights", type=Path, default=Path("pytorch_model.bin"))
    parser.add_argument("--out", type=Path, default=Path("runs/within-bin-scaled"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--target", type=float, choices=(0.95, 0.96), default=0.95,
                        help="Nominal agreement target for split conformal calibration.")
    options = parser.parse_args()
    if options.batch < 1:
        parser.error("Batch size must be positive")
    modules = ("within_bin_adaptive.py", "within_bin_pixel.py", "within_bin.py", "video.py", "core.py")
    protocol = dict(code={name: sha(Path(__file__).with_name(name)) for name in modules},
                    split=sha(options.split / "split.csv"), weights=WEIGHT_SHA,
                    device=options.device, batch=options.batch, torch=torch.__version__)
    if json.loads((options.reference / "protocol.json").read_text(encoding="utf-8")) != protocol:
        parser.error("The reference pixel-ranking protocol must match this run")
    protocol["code"][Path(__file__).name] = sha(__file__)
    protocol["target"] = options.target
    protocol["predictor"] = sha(options.reference / "budget.json")
    protocol["reference_calibration"] = sha(options.reference / "calibration.json")
    options.out.mkdir(parents=True, exist_ok=True)
    lock = options.out / "protocol.json"
    if lock.is_file() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        parser.error("Configuration changed. Use a fresh output directory.")
    dump(lock, protocol)
    groups = ("dev",) if options.stage == "dev" else ("cal", "test")
    rows = {name: rows_at(options.split, name) for name in groups}
    chosen = [row for group in rows.values() for row in group]
    files = index_files(options.videos, chosen)
    if len(files) != len(chosen):
        parser.error("Missing clips")
    configuration = json.loads((options.reference / "budget.json").read_text(encoding="utf-8"))
    model = pretrained(options.weights, options.device)
    if options.stage == "dev":
        develop(model, rows["dev"], files, configuration, options)
    else:
        test(model, rows["test"], rows["cal"], files, configuration, options)


if __name__ == "__main__":
    main()
