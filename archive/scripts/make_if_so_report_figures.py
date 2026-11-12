from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager
import numpy as np


OUT = Path("outputs/google_doc_figures")
OUT.mkdir(parents=True, exist_ok=True)


def pick_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        if candidate in names:
            return candidate
    return "DejaVu Sans"


FONT = pick_font()
plt.rcParams.update({
    "font.family": FONT,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def box(ax, xy, wh, title, body, face, edge="#334155", title_color="#0f172a"):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.6, edgecolor=edge, facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + 0.03 * w, y + h - 0.14 * h, title, fontsize=13.5, fontweight="bold",
            color=title_color, va="top")
    ax.text(x + 0.03 * w, y + h - 0.48 * h, body, fontsize=10.7,
            color="#334155", va="top", linespacing=1.35)


def arrow(ax, start, end, label=""):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=2.0))
    if label:
        ax.text((start[0] + end[0]) / 2 + 0.012, (start[1] + end[1]) / 2,
                label, fontsize=12, fontweight="bold", color="#15803d", va="center")


def decision_flow():
    fig, ax = plt.subplots(figsize=(8.4, 11.6), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.985, "三个 “if so” 如何确定", ha="center", va="top",
            fontsize=21, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.947, "固定其他变量，只改变被测试环节；达到判定标准才进入下一步",
            ha="center", va="top", fontsize=11.5, color="#475569")

    box(ax, (0.08, 0.795), (0.84, 0.115),
        "Gate 1｜差异能否归因到预测或解释阶段？",
        "固定 mask，只换模型：fidelity 下降 3.3–21.9 pp\n"
        "固定模型，只换解释处理：subset size 变化 11.8–36.9 pp",
        "#eff6ff", edge="#2563eb")
    box(ax, (0.18, 0.680), (0.64, 0.072),
        "判定：YES",
        "两个受控实验都产生实质变化 → 两阶段都会贡献差异。",
        "#dcfce7", edge="#16a34a")
    arrow(ax, (0.5, 0.795), (0.5, 0.754))

    box(ax, (0.08, 0.505), (0.84, 0.128),
        "Gate 2｜排除图像管线后，共形子集提取本身可靠吗？",
        "修正有限样本分位数 + stable suffix；14 项测试全部通过\n"
        "每个置信度 20,000 次仿真：实测 coverage 均达到名义目标",
        "#f5f3ff", edge="#7c3aed")
    box(ax, (0.18, 0.385), (0.64, 0.078),
        "判定：YES（有条件）",
        "在校准/测试可交换且预测过程确定时，可相信边际 fidelity 保证。",
        "#dcfce7", edge="#16a34a")
    arrow(ax, (0.5, 0.680), (0.5, 0.634))
    arrow(ax, (0.5, 0.505), (0.5, 0.465))

    box(ax, (0.08, 0.190), (0.84, 0.135),
        "Gate 3｜可以把同一共形方法迁移到文本吗？",
        "只替换特征单元：pixel / superpixel → token / clinical chunk\n"
        "保持 prediction path → corrected exact → stable suffix 不变",
        "#fff7ed", edge="#ea580c")
    box(ax, (0.18, 0.072), (0.64, 0.078),
        "判定：YES，但当前只是流程验证",
        "token 任务有标签泄漏；clinical chunk 接口已通过\n真实 MIMIC 结果仍待运行。",
        "#fef3c7", edge="#d97706")
    arrow(ax, (0.5, 0.385), (0.5, 0.326))
    arrow(ax, (0.5, 0.190), (0.5, 0.152))

    ax.text(0.5, 0.012,
            "关键区别：Gate 2 验证的是“保持模型预测”的统计保证，不是解释的因果或医学正确性。",
            ha="center", va="bottom", fontsize=11.5, color="#991b1b", fontweight="bold")
    fig.savefig(OUT / "if_so_decision_flow.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def evidence_summary():
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), dpi=180)
    fig.suptitle("判定门的关键证据", fontsize=20, fontweight="bold", color="#0f172a", y=0.98)

    ax = axes[0, 0]
    methods = ["总体", "Superpixel", "Summed"]
    size = np.array([0.103, 0.0247, 0.596])
    fidelity = np.array([0.0226, 0.0174, 0.0055])
    x = np.arange(len(methods))
    w = 0.36
    ax.bar(x - w/2, size, w, label="subset size MAE", color="#60a5fa")
    ax.bar(x + w/2, fidelity, w, label="fidelity MAE", color="#34d399")
    ax.set_title("A. 复现误差集中在 subset size", fontweight="bold")
    ax.set_xticks(x, methods)
    ax.set_ylim(0, 0.66)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[0, 1]
    labels = ["去 label smoothing", "ImageNet V1 初始化"]
    lows = np.array([3.3, 18.6])
    highs = np.array([4.6, 21.9])
    y = np.arange(2)
    ax.hlines(y, lows, highs, color="#2563eb", linewidth=8, alpha=0.75)
    ax.scatter(lows, y, color="#1d4ed8", s=45)
    ax.scatter(highs, y, color="#1d4ed8", s=45)
    for i, (lo, hi) in enumerate(zip(lows, highs)):
        ax.text(hi + 0.5, i, f"{lo:.1f}–{hi:.1f} pp", va="center", fontsize=10)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 25)
    ax.set_xlabel("固定 mask 后 fidelity 下降（百分点）")
    ax.set_title("B. 预测阶段会显著改变 fidelity", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)

    ax = axes[1, 0]
    labels = ["pixelwise subset size", "scaled subset size", "fidelity（最大）"]
    vals = [36.9, 11.8, 2.34]
    colors = ["#f97316", "#fb923c", "#94a3b8"]
    bars = ax.barh(labels, vals, color=colors)
    ax.invert_yaxis()
    ax.set_xlim(0, 40)
    ax.set_xlabel("不同解释处理造成的范围（百分点）")
    ax.set_title("C. 解释阶段更影响 subset size", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    for bar, val in zip(bars, vals):
        ax.text(val + 0.7, bar.get_y() + bar.get_height()/2, f"{val:g}", va="center")

    ax = axes[1, 1]
    nominal = np.array([85, 90, 95, 99])
    empirical = np.array([86.09, 90.69, 95.88, 99.71])
    ax.plot([84, 100], [84, 100], linestyle="--", color="#94a3b8", label="名义值 = 实测值")
    ax.plot(nominal, empirical, marker="o", linewidth=2.3, color="#7c3aed", label="20,000 次仿真")
    for x0, y0 in zip(nominal, empirical):
        ax.text(x0 + 0.15, y0 + 0.15, f"{y0:.2f}%", fontsize=9)
    ax.set_xlim(84, 100.5)
    ax.set_ylim(84, 100.5)
    ax.set_xlabel("名义 coverage（%）")
    ax.set_ylabel("实测 coverage（%）")
    ax.set_title("D. 共形层达到有限样本目标", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)

    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.4, w_pad=2.5)
    fig.savefig(OUT / "if_so_evidence_summary.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    decision_flow()
    evidence_summary()
    print(f"font={FONT}")
    for path in sorted(OUT.glob("if_so_*.png")):
        print(path.resolve())
