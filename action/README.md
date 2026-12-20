# Video action explanations

This directory reproduces the spatiotemporal masking experiment on six Something-Something V2 validation classes. It uses a frozen VideoMAE-Base classifier and reports agreement with its original top-1 prediction and the fraction of input retained.

## Install and check

Use Python 3.10 or later. For a full run, install PyTorch for your CUDA version before installing the requirements. The recorded run used PyTorch 2.9.0 with CUDA 12.8 and batch size 4. The offline checks run without a GPU, model weights, or dataset. The decoder uses FFmpeg on the system path or the executable supplied by `imageio-ffmpeg`. Set `FFMPEG` if you need to select an executable explicitly.

Run these commands from the repository root.

```text
python -m pip install -r action/requirements.txt
cd action
python -m unittest discover -s . -p "test_action.py" -v
python simulate.py runs/smoke/simulation.json
python diagnostic.py runs/smoke/diagnostic
```

The simulation checks clip-level calibration over a synthetic split. The motion diagnostic generates its own video files and checks decoding, attribution, and masking. Neither reports classifier performance on Something-Something V2.

## Model, clips, and split

1. Download `pytorch_model.bin` from the [MCG-NJU VideoMAE-Base SSv2 checkpoint](https://huggingface.co/MCG-NJU/videomae-base-finetuned-ssv2/blob/main/pytorch_model.bin) into this directory. The loader verifies its SHA-256 before loading the weights.
2. Obtain Something-Something V2 from its [official distribution](https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads) and follow its license. Place the required clips under `videos/` as `<id>.webm`. Subdirectories are supported. For split archives, `python extract.py --help` describes selective extraction.
3. Use [official/split.csv](official/split.csv) for the recorded 60/200/240 clip split. To regenerate it, run `python prepare.py <labels-directory-or-zip> config.json runs/split-rebuilt` with the official labels and compare the ordered rows to the checked-in manifest. You can override the manifest directory with `--split`.

The repository contains the split IDs, model configuration, and code. Obtain the videos and weights separately.

## Run the paper protocol

From this directory, run the following and keep `--out`, `--device`, `--batch`, and the block size consistent between calibration and evaluation.

```text
python experiment.py check --out runs/pdf_protocol
python experiment.py audit --out runs/pdf_protocol
python experiment.py cal --out runs/pdf_protocol --device cuda --batch 4
python experiment.py test --out runs/pdf_protocol --device cuda --batch 4
python checks/verify_pdf_protocol.py runs/pdf_protocol official
python checks/render_method_figure.py --run runs/pdf_protocol
```

Review any duplicate candidates from the audit before calibration. Calibration records each clip's full 20-stage prediction trace. It uses the first stage after the last disagreement as the score and the 191st smallest of 200 scores for each rule. Each evaluation clip uses that rule's fixed stage. `--device cpu --batch 1` also runs the protocol. Use a fresh output directory for a different configuration. `--limit` is an engineering option and produces a different run from the paper.

The default masks group two sampled frames and a 32-by-32 spatial region per block. A selects spatial blocks within each time bin, B selects whole time bins, C ranks all spatiotemporal blocks globally, and D selects time bins first and spatial blocks second. `--spatial-block-size 16` is a separate experiment.

The paper uses `cal/summary.json` and `test/summary.json` for its main table. The verifier recomputes the stage, agreement counts, mean retained volume, and paired bootstrap intervals from the per-clip records. Figure 1 uses calibration clip 138149 and is saved as PDF and PNG under the selected run directory. To rerun the exploratory development diagnostics, use `python experiment.py dev --compare-search --out runs/pdf_protocol --device cuda --batch 4` with the same calibration settings.
