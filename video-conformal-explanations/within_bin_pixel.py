"""Run fixed split-conformal within-bin masks at single-pixel resolution."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment import index_files, rows_at
from prepare import WEIGHT_SHA, dump, sha
from video import attribute, decode, normalize, predict, pretrained
from within_bin import STAGES, candidate_ranks, cutoff, masks_at, metrics, save_trace, score_bounds, score_suffix


def pixel_ranks(model, frames, device):
    x = normalize(frames).to(device)
    original, weights, _ = attribute(model, x, spatial_block_size=1)
    return x, original, candidate_ranks(weights, frames)


def predict_stages(model, x, ranks, stages, batch):
    stage_tensor = torch.as_tensor(stages, device=x.device)
    return predict(model, x, masks_at(ranks, stage_tensor), batch=batch)


def calibrate(model, clips, files, hashes, args):
    states = {}
    for minimum in (90, 80, 65, 1):
        for index, uid in enumerate(clips, 1):
            if uid in states:
                original, frames, ranks, prior = states[uid]
                low, high = score_bounds(prior, original, 1)
                if low == high:
                    continue
                x = normalize(frames).to(args.device)
            else:
                frames = decode(files[uid])
                x, original, ranks = pixel_ranks(model, frames, args.device)
                prior = None
            device_ranks = torch.as_tensor(ranks, device=x.device)
            path = score_suffix(lambda stages: predict_stages(model, x, device_ranks, stages, args.batch),
                                original, args.batch, minimum_stage=minimum, prior=prior, steps=(1,))
            states[uid] = original, frames, ranks, path
            print(f"calibration to {minimum}: {index}/{len(clips)} {uid}", flush=True)
        bounds = {uid: score_bounds(path, y, 1) for uid, (y, _, _, path) in states.items()}
        lo, hi = (cutoff([pair[i] for pair in bounds.values()]) for i in (0, 1))
        print(f"calibrated stage bounds: {lo}–{hi}", flush=True)
        if lo == hi:
            return {"q": lo, "score_bounds": bounds, "video_hashes": hashes}
    raise ValueError("Calibration did not resolve the percentile")


def evaluate(model, clips, files, stage, args):
    predictions, volumes = [], []
    for index, uid in enumerate(clips, 1):
        output = args.out / "evaluations" / f"{uid}.json"
        mask_path = args.out / "pixels" / f"{uid}.npz"
        video_hash = sha(files[uid])
        if output.is_file() and mask_path.is_file():
            result = json.loads(output.read_text(encoding="utf-8"))
            if result["video_hash"] != video_hash or result["q"] != stage:
                raise ValueError(f"Test inputs changed after evaluating clip {uid}")
        else:
            frames = decode(files[uid])
            x, original, ranks = pixel_ranks(model, frames, args.device)
            mask = masks_at(ranks, np.array([stage]))[0]
            prediction = original if stage == STAGES else predict(model, x, mask[None])[0]
            result = dict(metrics(mask, prediction == original), pred=prediction, y=original,
                          video_hash=video_hash, q=stage)
            save_trace(mask_path, mask=mask)
            dump(output, result)
        predictions.append(result["hit"])
        volumes.append(result["volume"])
        print(f"test {index}/{len(clips)} {uid}: {'match' if result['hit'] else 'changed'}", flush=True)
    return {"q": stage, "n": len(clips), "matches": sum(predictions), "hit": float(np.mean(predictions)),
            "volume": float(np.mean(volumes)), "spatial_block_size": 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("official"))
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--weights", type=Path, default=Path("pytorch_model.bin"))
    parser.add_argument("--out", type=Path, default=Path("runs/within-bin-pixel"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch size must be positive")
    calibration_rows = rows_at(args.split, "cal")
    test_rows = rows_at(args.split, "test")
    ids_by_split = [[row["id"] for row in group] for group in (calibration_rows, test_rows)]
    cal_ids, test_ids = ids_by_split
    files = index_files(args.videos, calibration_rows + test_rows)
    if set(files) != (set(cal_ids) | set(test_ids)):
        parser.error("Missing calibration or test clips")
    args.out.mkdir(parents=True, exist_ok=True)
    modules = ("within_bin_pixel.py", "within_bin.py", "video.py", "core.py")
    protocol = dict(code={name: sha(Path(__file__).with_name(name)) for name in modules},
                    split=sha(args.split / "split.csv"), weights=WEIGHT_SHA,
                    device=args.device, batch=args.batch, torch=torch.__version__)
    lock = args.out / "protocol.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        parser.error("Configuration changed. Use a fresh output directory.")
    dump(lock, protocol)
    model = pretrained(args.weights, args.device)
    hashes = {uid: sha(files[uid]) for uid in cal_ids}
    cal_path = args.out / "calibration.json"
    if cal_path.is_file():
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        if calibration["video_hashes"] != hashes:
            raise ValueError("Calibration videos changed")
    else:
        calibration = calibrate(model, cal_ids, files, hashes, args)
        dump(cal_path, calibration)
    (args.out / "pixels").mkdir(exist_ok=True)
    results = evaluate(model, test_ids, files, calibration["q"], args)
    dump(args.out / "summary.json", {"n_splits": 1, "policies": {"within_bin_conformal_1pct": {"original": results}}})
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
