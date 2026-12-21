import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import index_files, rows_at
from prepare import dump, sha
from video import decode, normalize, predict, pretrained
from within_bin import STAGES, UNOBSERVED, masks_at, score_bounds, score_suffix
from within_bin_adaptive import budget, clip_ranking
from within_bin_pixel import predict_stages


def main():
    source = Path(os.environ["VIDEO_PAPER_SOURCE"])
    ref = Path("runs/within-bin-adaptive-calibrated")
    out = Path("runs/paper-matched-baseline96")
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((ref / "budget.json").read_text())
    cached = json.loads((ref / "calibration.json").read_text())
    cal = rows_at(Path("official"), "cal")
    test = rows_at(Path("official"), "test")
    files = index_files(source / "videos", cal + test)
    model = pretrained(source / "pytorch_model.bin", "cuda")
    states, exact = {}, {}
    for i, row in enumerate(cal, 1):
        uid = row["id"]
        assert sha(files[uid]) == cached["video_hashes"][uid]
        frames = decode(files[uid])
        _, y, ranks, values = clip_ranking(model, frames, "cuda")
        base = budget(config["model"], values, y, config["known_labels"])
        low, high = (s + base for s in cached["score_bounds"][uid])
        assert 1 <= low <= high <= 100
        if low == high:
            exact[uid] = (low, high)
        else:
            prior = np.full(STAGES, UNOBSERVED, dtype=np.int16)
            prior[high - 1:] = y
            states[uid] = (frames, y, ranks, prior)
        print(f"read {i}/{len(cal)} {uid}", flush=True)

    rank = math.ceil((len(cal) + 1) * .96)
    while True:
        bounds = {**exact, **{uid: score_bounds(path, y, 1) for uid, (_, y, _, path) in states.items()}}
        lower, upper = np.sort(list(bounds.values()), axis=0)[rank - 1]
        print(f"matched fixed cutoff bounds {lower}, {upper}", flush=True)
        if lower == upper:
            q = int(lower)
            break
        point = int((lower + upper) // 2)
        pending = [uid for uid, (lo, hi) in bounds.items() if lo <= point < hi]
        for i, uid in enumerate(pending, 1):
            frames, y, ranks, prior = states[uid]
            x = normalize(frames).to("cuda")
            device_ranks = torch.as_tensor(ranks, device=x.device)
            result = score_suffix(lambda s: predict_stages(model, x, device_ranks, s, 16), y, 16,
                                  minimum_stage=point, prior=prior, steps=(1,))
            states[uid] = frames, y, ranks, result
            print(f"resolve {i}/{len(pending)} at {point}", flush=True)
    dump(out / "calibration.json", {"nominal": .96, "q": q, "rank": rank, "bounds": bounds})

    existing = Path("runs/within-bin-scaled-target96/evaluations")
    results = []
    for i, row in enumerate(test, 1):
        uid = row["id"]
        saved = json.loads((existing / f"{uid}.json").read_text())
        assert sha(files[uid]) == saved["video_hash"]
        if q == saved["stage"]:
            prediction, y, volume = saved["pred"], saved["y"], saved["volume"]
        elif q == 100:
            prediction, y, volume = saved["y"], saved["y"], 1.0
        else:
            x, y, ranks, _ = clip_ranking(model, decode(files[uid]), "cuda")
            assert y == saved["y"]
            mask = masks_at(ranks, np.array([q]))
            prediction, volume = predict(model, x, mask)[0], float(mask.mean())
        record = dict(id=uid, y=y, pred=prediction, hit=prediction == y, volume=volume, stage=q)
        dump(out / "evaluations" / f"{uid}.json", record)
        results.append(record)
        print(f"test {i}/{len(test)} {uid} {record['hit']}", flush=True)
    output = dict(q=q, n=len(results), hit=float(np.mean([r["hit"] for r in results])),
                  matches=sum(r["hit"] for r in results), volume=float(np.mean([r["volume"] for r in results])),
                  full=sum(r["volume"] == 1 for r in results), nominal=.96)
    dump(out / "summary.json", output)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
