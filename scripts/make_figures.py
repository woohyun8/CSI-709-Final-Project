"""Make figures/fig_pipeline.* and figures/fig_worked_examples.* (numbers copied from 02_full_pipeline.ipynb, Section 8). Run from the project root: python scripts/make_figures.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b3b3b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

os.makedirs("figures", exist_ok=True)
T, THR = 1.608, 0.9708

# ---------------------------------------------------------------- figure 1: pipeline
fig, ax = plt.subplots(figsize=(14, 3.6))
ax.set_xlim(0, 14); ax.set_ylim(0, 3.6); ax.axis("off")
steps = [
    ("Raw counts", "one cell x\n20,253 shared genes"),
    ("Normalize", "counts per 10k,\nlog1p"),
    ("Select + scale", "2,000 HVGs from\ntraining donors"),
    ("Classifier", "logistic regression\n-> 4 class scores"),
    ("Calibrate", "temperature scaling\nT fit on donor P1"),
    ("Abstain?", "accept if max prob\nis above threshold\n(set on P1, 0.05%)"),
]
fit_on = ["", "per cell", "training donors", "training donors", "calibration donor", "calibration donor"]
w, h, gap, x0, y0 = 2.0, 1.6, 0.3, 0.25, 1.2
for i, (name, desc) in enumerate(steps):
    x = x0 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#eef4fc" if i in (4, 5) else "white", ec=BLUE if i in (4, 5) else "#8c8c8c", lw=1.4))
    ax.text(x + w / 2, y0 + h - 0.35, name, ha="center", va="center", fontsize=12.5, weight="bold", color=INK)
    ax.text(x + w / 2, y0 + 0.6, desc, ha="center", va="center", fontsize=10, color=INK2, linespacing=1.35)
    if fit_on[i]:
        ax.text(x + w / 2, y0 - 0.28, f"fit on: {fit_on[i]}", ha="center", va="center", fontsize=9, color=INK2, style="italic")
    if i < len(steps) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.03, y0 + h / 2), (x + w + gap - 0.03, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=14, color="#8c8c8c", lw=1.4))
xe = x0 + 5 * (w + gap) + w
ax.text(x0, 3.35, "Pipeline: everything is fit on NYGC only, then applied unchanged to Tabula Sapiens and OneK1K",
        fontsize=13.5, weight="bold", color=INK, va="center")
ax.text(xe - w / 2, 0.45, "yes -> cell type label\nno  -> \"not sure\" (abstain)", ha="center", va="center", fontsize=10, color=INK)
ax.text(x0, 0.45, "Nothing is refit on external data; only the per-cell normalization is applied.",
        fontsize=10, color=INK2, va="center")
fig.savefig("figures/fig_pipeline.png", dpi=220, bbox_inches="tight", facecolor="white")
fig.savefig("figures/fig_pipeline.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- figure 2: worked examples
genes = ["CD3D", "CD3E", "MS4A1", "CD14", "LYZ", "NKG7", "GNLY", "KLRF1"]
gene_col = [BLUE, BLUE, GREY, GREY, GREY, ORANGE, ORANGE, ORANGE]   # T markers blue, NK-type markers orange
classes = ["B cell", "Monocyte", "NK cell", "T cell"]
ex = [
    dict(title="1  NYGC test cell", sub="4,013 UMIs, 1,448 genes", counts=[3, 4, 0, 0, 0, 16, 13, 0],
         raw=[0.0, 0.0, 0.0, 1.0], cal=[0.0001, 0.0001, 0.0004, 0.9994], truth="T cell",
         decision="T cell", verdict="label, correct"),
    dict(title="2  NYGC test cell", sub="3,599 UMIs, 1,519 genes", counts=[0, 0, 0, 0, 0, 33, 27, 4],
         raw=[0.0, 0.0004, 0.4394, 0.5601], cal=[0.0004, 0.0063, 0.4592, 0.5340], truth="NK cell",
         decision="ABSTAIN", verdict="not sure (would have been wrong)"),
    dict(title="3  Tabula Sapiens cell (donor TSP7)", sub="11,115 UMIs, 3,874 genes", counts=[0, 0, 0, 0, 0, 27, 57, 8],
         raw=[0.0, 0.0, 1.0, 0.0], cal=[0.0, 0.0, 1.0, 0.0], truth="T cell (TS label: CD8 T)",
         decision="NK cell", verdict="label, counted as wrong\nbut markers say NK"),
]
fig, axes = plt.subplots(3, 3, figsize=(15, 10.2), gridspec_kw={"width_ratios": [1.25, 1.25, 1.0], "hspace": 0.55, "wspace": 0.35})
fig.suptitle("One cell through every step: confident, abstained, and confidently 'wrong' on external data",
             x=0.06, ha="left", fontsize=15, weight="bold", color=INK, y=0.995)
for r, e in enumerate(ex):
    a1, a2, a3 = axes[r]
    # step 1: raw counts of marker genes
    a1.barh(genes[::-1], e["counts"][::-1], color=gene_col[::-1], height=0.62)
    for i, v in enumerate(e["counts"][::-1]):
        if v: a1.text(v + 0.8, i, f"{v}", va="center", fontsize=9.5, color=INK)
    a1.set_xlim(0, 64); a1.grid(axis="x", color=GRID, lw=0.6); a1.set_axisbelow(True)
    a1.spines[["top", "right"]].set_visible(False)
    a1.set_title(f"{e['title']}\nStep 1  raw counts ({e['sub']})", loc="left", fontsize=11, color=INK)
    a1.set_xlabel("UMI count")
    # steps 3-5: calibrated probabilities
    pred = max(range(4), key=lambda i: e["cal"][i])
    cols = [BLUE if (i == pred and e["decision"] != "ABSTAIN") else GREY for i in range(4)]
    a2.barh(classes, e["cal"], color=cols, height=0.55)
    a2.scatter(e["raw"], range(4), marker="|", s=180, color=INK, zorder=3)
    for i, v in enumerate(e["cal"]):
        a2.text(max(v, e["raw"][i]) + 0.03, i, f"{v:.3f}", va="center", fontsize=9.5, color=INK)
    a2.axvline(THR, color=INK, ls="--", lw=1.1)
    a2.text(THR - 0.01, 3.55, f"threshold {THR:.3f}", ha="right", va="bottom", fontsize=9, color=INK)
    a2.set_xlim(0, 1.18); a2.set_ylim(-0.6, 3.9)
    a2.grid(axis="x", color=GRID, lw=0.6); a2.set_axisbelow(True); a2.spines[["top", "right"]].set_visible(False)
    a2.set_title(f"Steps 3-5  calibrated probability (T = {T:.2f})\nbar = after scaling, | = before", loc="left", fontsize=11, color=INK)
    a2.set_xlabel("probability")
    # step 6: decision
    a3.axis("off")
    top = max(e["cal"])
    box_ec = BLUE if e["decision"] != "ABSTAIN" else "#8c8c8c"
    a3.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.94, clip_on=False, boxstyle="round,pad=0.02,rounding_size=0.05",
                                transform=a3.transAxes, fc="white", ec=box_ec, lw=1.6))
    a3.text(0.08, 0.84, "Step 6  decision", transform=a3.transAxes, fontsize=11, color=INK2)
    a3.text(0.08, 0.68, f"max prob {top:.3f} {'>=' if top >= THR else '<'} {THR:.3f}", transform=a3.transAxes, fontsize=11, color=INK)
    a3.text(0.08, 0.51, f"-> {e['decision']}", transform=a3.transAxes, fontsize=14, weight="bold", color=INK)
    a3.text(0.08, 0.35, f"true label: {e['truth']}", transform=a3.transAxes, fontsize=10, color=INK2)
    a3.text(0.08, 0.25, e["verdict"], transform=a3.transAxes, fontsize=10, color=INK2, va="top")
fig.text(0.06, 0.005, "Marker genes: blue = T cell (CD3D, CD3E), orange = NK/cytotoxic (NKG7, GNLY, KLRF1), grey = B cell and monocyte. "
         "Numbers from notebook Section 8 (baseline model).", fontsize=9.5, color=INK2)
fig.savefig("figures/fig_worked_examples.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig("figures/fig_worked_examples.pdf", bbox_inches="tight", facecolor="white")
print("done")
