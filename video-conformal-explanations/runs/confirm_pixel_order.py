import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diagnose_pixel_order import rank, rows_at, index_files, pretrained, attribute, decode, normalize
from within_bin import UNOBSERVED, STAGES, candidate_ranks, cutoff, masks_at, score_bounds, score_suffix
from within_bin_pixel import predict_stages
from prepare import dump
from video import predict


def resolve_raw(model, paths, originals, files):
    for cap in (90, 80, 65, 1):
        bounds = [score_bounds(paths[uid], originals[uid], 1) for uid in paths]
        lo, hi = (cutoff([p[i] for p in bounds]) for i in (0, 1))
        if lo == hi:
            return lo
        for index, (uid, path) in enumerate(paths.items(), 1):
            original = originals[uid]
            low, high = score_bounds(path, original, 1)
            if low == high or high <= cap:
                continue
            x = normalize(decode(files[uid])).to("cuda")
            observed, weights, _ = attribute(model, x, spatial_block_size=1)
            if observed != original:
                raise ValueError(f"Original prediction changed for {uid}")
            ranks = torch.as_tensor(rank(weights), device=x.device)
            paths[uid] = score_suffix(lambda s: predict_stages(model, x, ranks, s, 16), original, 16,
                                      minimum_stage=cap, prior=path, steps=(1,))
            print(f"raw calibration to {cap}: {index}/{len(paths)} {uid}", flush=True)
    bounds = [score_bounds(paths[uid], originals[uid], 1) for uid in paths]
    if any(lo != hi for lo, hi in bounds):
        raise ValueError("Unresolved raw scores")
    return cutoff([lo for lo, _ in bounds])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--diagnostic", required=True, type=Path)
    parser.add_argument("--main-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cal = rows_at(Path("official"), "cal")
    test = rows_at(Path("official"), "test")
    assert {r["id"] for r in cal}.isdisjoint(r["id"] for r in test)
    files = index_files(args.videos, cal + test)
    originals, paths = {}, {}
    for row in cal:
        uid = row["id"]
        trace = json.loads((args.diagnostic / f"{uid}.json").read_text(encoding="utf-8"))
        originals[uid] = trace["y"]
        raw = trace["predictions"]["raw"]
        paths[uid] = np.array([raw[str(s)] if s >= 90 else UNOBSERVED for s in range(1, STAGES + 1)])
    model = pretrained(args.weights, "cuda")
    q_raw = resolve_raw(model, paths, originals, files)
    main_cal = json.loads((args.main_run / "calibration.json").read_text(encoding="utf-8"))
    empirical = [cutoff([s[i] for s in main_cal["score_bounds"].values()], corrected=False) for i in (0, 1)]
    if empirical[0] != empirical[1]:
        raise ValueError("Empirical cutoff unresolved")
    schemes = {"within_bin_empirical": ("within_bin", empirical[0]),
               "raw_conformal": ("raw", q_raw),
               "within_bin_at_raw_budget": ("within_bin", q_raw),
               "raw_at_main_budget": ("raw", main_cal["q"])}
    dump(args.out / "schemes.json", schemes)
    print(schemes, flush=True)
    outcomes = {}
    for index, row in enumerate(test, 1):
        uid = row["id"]
        path = args.out / f"{uid}.json"
        if path.is_file():
            outcomes[uid] = json.loads(path.read_text(encoding="utf-8"))
            continue
        frames = decode(files[uid])
        x = normalize(frames).to("cuda")
        original, weights, _ = attribute(model, x, spatial_block_size=1)
        main = json.loads((args.main_run / "evaluations" / f"{uid}.json").read_text(encoding="utf-8"))
        if main["y"] != original:
            raise ValueError(f"Original prediction changed for {uid}")
        ranks = {"within_bin": candidate_ranks(weights, frames), "raw": rank(weights)}
        masks = np.concatenate([masks_at(ranks[mode], np.array([stage])) for mode, stage in schemes.values()])
        preds = predict(model, x, masks, batch=8)
        result = {name: {"hit": predicted == original, "pred": predicted, "q": stage,
                         "volume": float(mask.mean())}
                  for (name, (_, stage)), predicted, mask in zip(schemes.items(), preds, masks)}
        result["within_bin_conformal"] = {key: main[key] for key in ("hit", "pred", "q", "volume")}
        outcomes[uid] = result
        dump(path, result)
        print(f"comparison test {index}/{len(test)} {uid}", flush=True)
    summary = {}
    for name in next(iter(outcomes.values())):
        measures = [p[name] for p in outcomes.values()]
        matches = sum(p["hit"] for p in measures)
        summary[name] = dict(n=len(measures), matches=matches, hit=matches/len(measures),
                             q=measures[0]["q"], volume=float(np.mean([p["volume"] for p in measures])))
    dump(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
