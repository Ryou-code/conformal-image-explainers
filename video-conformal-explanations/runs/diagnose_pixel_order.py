import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import index_files, rows_at
from prepare import dump
from video import attribute, decode, normalize, pretrained
from within_bin import BLOCK_SIZE, MASK_SIGMA, RANDOM_SEED, candidate_ranks, score_bounds, cutoff, unit_mass
from within_bin_pixel import predict_stages


def rank(values):
    rows = values.reshape(len(values), -1)
    return np.argsort(np.argsort(-rows, axis=1, kind="stable"), axis=1).reshape(values.shape).astype(np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = rows_at(Path("official"), "cal")
    files = index_files(args.videos, rows)
    model = pretrained(args.weights, "cuda")
    full_grid = [50, 75, 85, *range(90, 100)]
    random_grid = [50, 75, 85, 90, 94, 95, 96]
    pixel_sigma = (MASK_SIGMA[0], MASK_SIGMA[1] * BLOCK_SIZE, MASK_SIGMA[2] * BLOCK_SIZE)

    results = {}
    for index, row in enumerate(rows, 1):
        uid = row["id"]
        path = args.out / f"{uid}.json"
        if path.is_file():
            results[uid] = json.loads(path.read_text(encoding="utf-8"))
            continue
        frames = decode(files[uid])
        x = normalize(frames).to("cuda")
        original, weights, conf = attribute(model, x, spatial_block_size=1)
        rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, int(uid)]))
        n = weights.shape[-2] * weights.shape[-1]
        orderings = {
            "within_bin": (candidate_ranks(weights, frames), full_grid),
            "raw": (rank(weights), full_grid),
            "smooth_attribution": (rank(gaussian_filter(unit_mass(weights), sigma=pixel_sigma, mode="nearest")), full_grid),
            "random": (np.stack([rng.permutation(n) for _ in weights]).reshape(weights.shape).astype(np.int32), random_grid),
        }
        predictions = {}
        for name, (ranking, stages) in orderings.items():
            ranking = torch.as_tensor(ranking, device=x.device)
            preds = predict_stages(model, x, ranking, np.array(stages), batch=16)
            predictions[name] = {str(s): y for s, y in zip([*stages, 100], [*preds, original])}
        results[uid] = {"y": original, "confidence": conf, "predictions": predictions}
        dump(path, results[uid])
        print(f"diagnostic {index}/{len(rows)} {uid}", flush=True)

    summary = {}
    for name, grid in {"within_bin": full_grid, "raw": full_grid, "smooth_attribution": full_grid,
                       "random": random_grid}.items():
        n_fail = {stage: sum(row["predictions"][name][str(stage)] != row["y"] for row in results.values())
                  for stage in grid}
        summary[name] = {"n": len(rows), "point_failures": n_fail}
        if name != "random":
            paths = [{int(stage): pred for stage, pred in row["predictions"][name].items() if int(stage) >= 90}
                     for row in results.values()]
            y = [row["y"] for row in results.values()]
            scores = [score_bounds(np.array([p.get(stage, -1) for stage in range(1, 101)]), original, 1)
                      for p, original in zip(paths, y)]
            union = {stage: sum(any(p[k] != original for k in range(stage, 101)) for p, original in zip(paths, y))
                     for stage in range(90, 100)}
            summary[name].update(tail_failures=union, score_bounds=scores,
                                 conformal_q=[cutoff([s[j] for s in scores]) for j in (0, 1)])
    dump(args.out / "summary.json", summary)
    for name, result in summary.items():
        print(name, {key: value for key, value in result.items() if key != "score_bounds"})


if __name__ == "__main__":
    main()
