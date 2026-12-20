import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Rectangle
import numpy as np


action = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(action))
from core import masks


parser = argparse.ArgumentParser(description="Render Figure 1 from the paper's calibration trace.")
parser.add_argument("--run", type=Path, default=Path("runs/pdf_protocol"))
parser.add_argument("--out", type=Path, default=Path("runs/pdf_protocol/method-figure"))
args = parser.parse_args()
clip_id = "138149"
stage = 10
calibration = args.run / "cal"
with np.load(calibration / f"{clip_id}.npz") as archive:
    weights = archive["weights"]
record = json.loads((calibration / f"{clip_id}.json").read_text(encoding="utf-8"))
rules = [
    ("A", "Within-bin", "Select space in every bin"),
    ("B", "Time-only", "Keep full spatial grids"),
    ("C", "Global", "Rank all blocks together"),
    ("D", "Time-first", "Mask marked in panel (b)"),
]
selected = {rule: masks(weights, rule, [stage])[0] for rule, _, _ in rules}
for rule, mask in selected.items():
    assert mask.sum() == record[rule]["sizes"][stage - 1]

path = record["D"]
agrees = np.asarray(path["trajectory"]) == record["y"]
first_match = int(np.flatnonzero(agrees)[0]) + 1
last_mismatch = int(np.flatnonzero(~agrees)[-1]) + 1
clip_score = last_mismatch + 1
assert (first_match, clip_score) == (path["first"], path["score"])
assert first_match < last_mismatch == stage

ink = "#152637"
muted = "#435465"
grid = "#bcc8d3"
masked = "#eef2f5"
blue = "#235982"
pale_blue = "#eaf2f8"
rust = "#a04321"
wheat = colors.LinearSegmentedColormap.from_list(
    "attribution", ["#fbf2e5", "#e5ad66", "#9a3e1c"]
)
norm = colors.PowerNorm(0.55, vmin=0, vmax=np.percentile(weights, 98))
matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

fig = plt.figure(figsize=(7, 5.45), facecolor="white")
canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, 700), ylim=(-24, 521))
canvas.set_axis_off()


def text(x, y, value, *, size=8.5, color=ink, bold=False, ha="left"):
    canvas.text(
        x, y, value, fontsize=size, color=color, ha=ha, va="center",
        fontweight="bold" if bold else "normal",
    )


def rect(x, y, width, height, *, color, edge="none", linewidth=0, zorder=1):
    canvas.add_patch(
        Rectangle((x, y), width, height, facecolor=color, edgecolor=edge,
                  linewidth=linewidth, zorder=zorder)
    )


def tile(data, cx, cy, *, attribution=False):
    side = 42
    unit = side / 7
    left, bottom = cx - side / 2, cy - side / 2
    for row, col in np.ndindex(data.shape):
        value = data[row, col]
        color = wheat(norm(value)) if attribution else (blue if value else masked)
        rect(left + unit * col, bottom + unit * (6 - row), unit, unit,
             color=color, edge="white", linewidth=0.36)
    rect(left, bottom, side, side, color="none", edge=grid, linewidth=0.55, zorder=3)


text(20, 501, "(a) Candidate masks", size=12.5, bold=True)
text(20, 480, r"One clip at candidate stage $j=10$ (50% attribution target)",
     size=9.2, color=muted)
text(465, 480, "Two frames per grid", size=9, color=muted)
rect(489, 495.5, 11, 11, color=blue)
text(505, 501, "Retained", size=8.4)
rect(586, 495.5, 11, 11, color=masked, edge=grid, linewidth=0.55)
text(602, 501, "Masked", size=8.4)

centers = np.linspace(225, 638, 8)
text(20, 456, "Time bin", size=9, color=muted)
for index, center in enumerate(centers, 1):
    text(center, 456, str(index), size=9, color=muted, ha="center")

text(20, 430, "Input attribution", size=9.1, bold=True)
text(20, 413, "Block sum of |gradient × input|", size=8.2, color=muted)
for index, center in enumerate(centers):
    tile(weights[index], center, 421, attribution=True)

canvas.hlines(391, 20, 680, color=grid, linewidth=0.55)
for (rule, title, detail), y in zip(rules, (361, 306, 251, 196)):
    if rule == "D":
        rect(14, y - 26, 658, 52, color="none", edge=rust, linewidth=0.85, zorder=3)
    row_color = rust if rule == "D" else ink
    text(20, y + 7, rule, size=10.2, bold=True, color=row_color)
    text(41, y + 7, title, size=9.6, bold=True, color=row_color)
    text(41, y - 9, detail, size=8.5, color=muted)
    for index, center in enumerate(centers):
        tile(selected[rule][index], center, y)

canvas.hlines(161, 20, 680, color=grid, linewidth=0.65)
text(20, 141, "(b) Per-clip calibration score", size=12.5, bold=True)
text(20, 121, "Agreement with the full-clip prediction for rule D",
     size=9.2, color=muted)
canvas.scatter([518], [122], marker="o", s=24, color=blue, linewidth=0)
text(530, 122, "Match", size=8.3)
canvas.scatter([591], [122], marker="x", s=24, color=rust, linewidth=1.15)
text(603, 122, "Mismatch", size=8.3)

stage_x = np.linspace(39, 657, len(agrees))
x_match = stage_x[first_match - 1]
x_last = stage_x[last_mismatch - 1]
x_score = stage_x[clip_score - 1]
rect(x_score - 15, 68, 675 - (x_score - 15), 34, color=pale_blue, zorder=0)
canvas.scatter(stage_x[agrees], np.full(agrees.sum(), 87), s=24, color=blue,
               linewidth=0, zorder=4)
canvas.scatter(stage_x[~agrees], np.full((~agrees).sum(), 87), marker="x", s=25,
               color=rust, linewidth=1.1, zorder=4)
canvas.scatter([x_last], [87], s=85, facecolors="none", edgecolors=rust,
               linewidth=0.85, zorder=5)
for index, center in enumerate(stage_x, 1):
    highlight = {last_mismatch: rust, clip_score: blue}
    text(center, 57, str(index), size=9, color=highlight.get(index, muted),
         bold=index in highlight, ha="center")
canvas.vlines([x_match, x_last, x_score], 29, 46, colors=[grid, rust, blue],
              linewidths=[0.8, 1.0, 1.1])
text(x_match, 19, "First match", size=9, color=muted, ha="center")
text(x_last - 6, 19, "D mask in (a)", size=9, color=rust, bold=True, ha="right")
text(x_score + 6, 19, r"Clip score $s(x)=11$", size=9.6, color=blue, bold=True)
text(20, -7, r"Candidate stage $j$ varies within a clip. Calibrated stage $q$ is set across clips.",
     size=9, color=muted)

out = args.out
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "spatiotemporal-conformal-method.pdf")
fig.savefig(out / "spatiotemporal-conformal-method.png", dpi=220)
print(f"Clip {clip_id}, stage {stage}, first match {first_match}, "
      f"last mismatch {last_mismatch}, clip score {clip_score}")
