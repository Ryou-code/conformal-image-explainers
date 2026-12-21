# Within-bin conformal video explanations

Run from the extracted `video-conformal-explanations/` directory. The recorded 60/200/240 development,
calibration, and evaluation split is in `official/split.csv`.

Use Python 3.10 or later. The recorded pixel runs used PyTorch 2.9.0 with CUDA
12.8 and batch size 16. Install the dependencies with
`python -m pip install -r requirements.txt`. The decoder uses FFmpeg or the
`imageio-ffmpeg` executable.

Download `pytorch_model.bin` from the [frozen VideoMAE checkpoint](https://huggingface.co/MCG-NJU/videomae-base-finetuned-ssv2)
into this directory. Obtain the [Something-Something V2 clips](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads)
separately. Place the selected clips under `videos/` as `<id>.webm`. Run
`python extract.py --help` to extract the selected clips from the official archive pieces.

## Main evaluation and matched fixed-area control

Start with fresh output directories. Use the same device and batch size for
the additive reference and scaled-policy runs. The first two commands fit the
base budget and produce the calibration reference for the scaled and matched
fixed-area runs. The commands write per-run `summary.json` files.

```powershell
python within_bin_adaptive.py dev --out runs/within-bin-adaptive-calibrated --device cuda --batch 16
python within_bin_adaptive.py test --out runs/within-bin-adaptive-calibrated --device cuda --batch 16
python within_bin_scaled.py test --target 0.95 --out runs/within-bin-scaled --device cuda --batch 16
python within_bin_scaled.py test --target 0.96 --out runs/within-bin-scaled-target96 --device cuda --batch 16
$env:VIDEO_PAPER_SOURCE = (Get-Location).Path
python runs/paper_matched_baseline.py
```

In a POSIX shell, use `VIDEO_PAPER_SOURCE="$PWD" python runs/paper_matched_baseline.py`
for the fixed-area control.

## Additional controls and split sensitivity

```powershell
python within_bin_pixel.py --out runs/within-bin-conformal-pixel --device cuda
python runs/diagnose_pixel_order.py --videos videos --weights pytorch_model.bin --out runs/within-bin-pixel-diagnostic
python runs/confirm_pixel_order.py --videos videos --weights pytorch_model.bin --diagnostic runs/within-bin-pixel-diagnostic --main-run runs/within-bin-conformal-pixel --out runs/within-bin-pixel-comparison
python within_bin.py trace --out runs/within-bin-polished --device cuda --batch 12
python within_bin.py evaluate --out runs/within-bin-polished --device cuda --batch 12
```

The split-sensitivity results are in `runs/within-bin-polished/splits.csv`.

## How the video code is organized

| File | What it does |
| --- | --- |
| [video.py](video.py) | Decodes clips, samples 16 frames, and runs the frozen VideoMAE classifier. |
| [within_bin_adaptive.py](within_bin_adaptive.py) | Ranks pixels within two-frame bins, fits the base area predictor, and runs the additive-residual control. |
| [within_bin_scaled.py](within_bin_scaled.py) | Calibrates the clip-dependent scaled residual and evaluates prediction agreement and retained area. |
| [within_bin_pixel.py](within_bin_pixel.py) and [within_bin.py](within_bin.py) | Run the fixed-area pixel control and the earlier 16-pixel split-sensitivity experiment. |
| [runs/](runs/) | Computes the matched fixed-area control and the attribution and random-ranking comparisons. |

The main 96% run writes `runs/within-bin-scaled-target96/summary.json` and
per-clip records under `evaluations/` in the same run directory. The matched
fixed-area result is in `runs/paper-matched-baseline96/summary.json`. The
reported evaluation reproduced 231 of 240 full-clip predictions at a mean
retained area of 63.67%. These are reference values from the recorded run.
