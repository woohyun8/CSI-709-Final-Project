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
    ("Normalize", "scale each cell to\nthe same total,\nthen log"),
    ("Select + scale", "2,000 most variable\ngenes, chosen on\ntraining donors"),
    ("Classifier", "logistic regression\n(or random forest,\nor MLP)\n-> 4 class scores"),
    ("Calibrate", "adjust confidence\nwith one number T,\nset on donor P1"),
    ("Abstain?", "label if confidence\nis above threshold\n(set on P1, 0.05%)"),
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
ax.text(x0, 3.35, "The model is trained on NYGC only, then tested on Tabula Sapiens and OneK1K without retraining",
        fontsize=13.5, weight="bold", color=INK, va="center")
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

# ---------------------------------------------------------------- figure 3: worked examples, simple version for slides
rows = [
    dict(name="Cell 1", src="NYGC test donor", label="T cell", t=7, nk=0, pred="T cell", conf=0.999,
         decision="Labeled T cell", note="Correct", col=BLUE),
    dict(name="Cell 2", src="NYGC test donor", label="NK cell", t=0, nk=4, pred="T cell", conf=0.534,
         decision="Not sure (abstain)", note="Would have been wrong: it is NK", col=GREY),
    dict(name="Cell 3", src="Tabula Sapiens", label="T cell", t=0, nk=8, pred="NK cell", conf=1.000,
         decision="Labeled NK cell", note="Scored wrong, but its genes say NK", col=ORANGE),
]
fig, ax = plt.subplots(figsize=(14, 5.6))
ax.set_xlim(0, 14); ax.set_ylim(0, 5.6); ax.axis("off")
heads = [(0.2, "Cell"), (3.0, "Marker genes (RNA count)"), (7.2, "Model's confidence"), (11.0, "Decision")]
for x, t in heads:
    ax.text(x, 5.25, t, fontsize=12.5, weight="bold", color=INK, va="center")
ax.plot([0.2, 13.8], [4.95, 4.95], color=GRID, lw=1.2)
gx, gw, gmax = 4.9, 1.8, 10     # gene bars
cx, cw = 7.2, 3.2               # confidence bar
for i, r in enumerate(rows):
    y = 4.1 - i * 1.45
    ax.text(0.2, y + 0.2, r["name"], fontsize=13, weight="bold", color=INK, va="center")
    ax.text(0.2, y - 0.15, r["src"], fontsize=10.5, color=INK2, va="center")
    ax.text(0.2, y - 0.45, f"dataset label: {r['label']}", fontsize=10.5, color=INK2, va="center")
    for j, (gname, v, c) in enumerate([("T-cell genes (CD3D, CD3E)", r["t"], BLUE), ("NK-only gene (KLRF1)", r["nk"], ORANGE)]):
        yy = y + 0.18 - j * 0.42
        ax.text(gx - 0.1, yy, gname, fontsize=10, color=INK2, ha="right", va="center")
        ax.add_patch(plt.Rectangle((gx, yy - 0.13), gw, 0.26, fc="#f2f2f2", ec="none"))
        if v: ax.add_patch(plt.Rectangle((gx, yy - 0.13), gw * v / gmax, 0.26, fc=c, ec="none"))
        ax.text(gx + gw * max(v, 0) / gmax + 0.08, yy, str(v), fontsize=10.5, color=INK, va="center")
    ax.add_patch(plt.Rectangle((cx, y - 0.2), cw, 0.4, fc="#f2f2f2", ec="none"))
    ax.add_patch(plt.Rectangle((cx, y - 0.2), cw * r["conf"], 0.4, fc=r["col"], ec="none"))
    ax.plot([cx + cw * THR] * 2, [y - 0.32, y + 0.32], color=INK, ls="--", lw=1.2)
    ax.text(cx, y + 0.42, f"{r['pred']}  {r['conf']:.3f}", fontsize=11, color=INK, va="center")
    if i == 0:
        ax.text(cx + cw * THR, y - 0.48, f"threshold {THR:.3f}", fontsize=9, color=INK, ha="center", va="center")
    ax.text(11.0, y + 0.15, r["decision"], fontsize=12.5, weight="bold", color=INK, va="center")
    ax.text(11.0, y - 0.22, r["note"], fontsize=10.5, color=INK2, va="center")
    if i < 2:
        ax.plot([0.2, 13.8], [y - 0.75, y - 0.75], color=GRID, lw=0.8)
fig.savefig("figures/fig_worked_examples_simple.png", dpi=220, bbox_inches="tight", facecolor="white")
fig.savefig("figures/fig_worked_examples_simple.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- figure 4: one cell, five stages (instructor feedback)
# Cell 2 (NYGC test donor, labeled NK). Model-input values: normalize_total(1e4) + log1p of the raw counts below.
import math
genes4 = ["CD3D", "SLIT3", "NKG7", "KLRF1"]
raw4 = [0, 1, 33, 4]
tot4 = 3599
resc4 = [c / tot4 * 1e4 for c in raw4]
norm4 = [math.log1p(v) for v in resc4]
cls4 = ["T cell", "NK cell", "Monocyte", "B cell"]
pred4 = [0.5601, 0.4394, 0.0004, 0.0]
cal4 = [0.5340, 0.4592, 0.0063, 0.0004]
fig = plt.figure(figsize=(19, 7.0))
gs = fig.add_gridspec(1, 5, wspace=0.5, width_ratios=[1.15, 1.6, 1, 1, 0.95], left=0.02, right=0.98, top=0.80, bottom=0.34)
titles4 = ["1  Raw gene expression", "2  Model input", "3  Prediction", "4  Calibrated probability", "5  Abstention decision"]
what4 = ["We count how many RNA molecules\nof each gene were caught in\nthis one cell.",
         "Put every cell on the same scale (per 10,000,\nthen log), then divide each gene by how much\nit usually varies (SD).",
         "The model gives every gene a small\nweight for each cell type and adds\nthem up. For this cell, the large\nSLIT3 value gave T the higher score,\neven though NK genes are on.",
         f"We divide the scores by T = {T:.2f}\n(set on donor P1) so the model is not\noverconfident. The answer is still T;\nonly the confidence goes down.",
         f"The model answers only if its top\nconfidence is at least {THR:.3f} (set on\nP1 so that only 0.05% of its answers\nare wrong). Otherwise it says\n'not sure'."]
axs = [fig.add_subplot(gs[0, k]) for k in range(5)]
for k, a in enumerate(axs):
    a.set_title(titles4[k] + "\n", loc="left", fontsize=13, weight="bold", color=INK)
    a.text(0, -0.24, what4[k], transform=a.transAxes, fontsize=10.5, color=INK2, va="top", linespacing=1.4)
# 1 raw
col4 = lambda g: BLUE if g in ("CD3D", "CD3E") else ("#8c8c8c" if g == "SLIT3" else ORANGE)
a = axs[0]; a.axis("off")
a.text(0.48, 0.93, "count", fontsize=10, color=INK2, ha="right", transform=a.transAxes)
a.text(0.56, 0.93, "marks", fontsize=10, color=INK2, transform=a.transAxes)
marks4 = ["T cell", "rare in blood", "NK cell*", "NK cell"]
for i, (g, c, mk) in enumerate(zip(genes4, raw4, marks4)):
    a.text(0.02, 0.78 - i * 0.16, g, fontsize=12, color=col4(g), weight="bold", transform=a.transAxes)
    a.text(0.48, 0.78 - i * 0.16, f"{c}", fontsize=12, color=INK, ha="right", transform=a.transAxes)
    a.text(0.56, 0.78 - i * 0.16, mk, fontsize=10.5, color=col4(g), transform=a.transAxes)
a.text(0.02, 0.06, f"total: {tot4:,} counts", fontsize=10.5, color=INK2, transform=a.transAxes)
# 2 model input
sd4 = {"CD3D": 0.949, "SLIT3": 0.015, "NKG7": 1.480, "KLRF1": 0.686}      # scaler.scale_ (training donors)
sc4 = {"CD3D": 0.00, "SLIT3": 88.66, "NKG7": 3.06, "KLRF1": 3.64}        # value fed to the model
a = axs[1]; a.axis("off")
for xh, h in [(0.42, "rescaled"), (0.60, "log"), (0.80, "÷ SD"), (0.99, "scaled")]:
    a.text(xh, 0.93, h, fontsize=10, color=INK2, ha="right", transform=a.transAxes)
for i, (g, r, v) in enumerate(zip(genes4, resc4, norm4)):
    y = 0.78 - i * 0.16
    hot = g == "SLIT3"
    a.text(0.02, y, g, fontsize=12, color=col4(g), weight="bold", transform=a.transAxes)
    a.text(0.42, y, f"{r:.1f}", fontsize=12, color=INK, ha="right", transform=a.transAxes)
    a.text(0.60, y, f"{v:.2f}", fontsize=12, color=INK, ha="right", transform=a.transAxes)
    a.text(0.80, y, f"{sd4[g]:.3f}", fontsize=12, color="#c0392b" if hot else INK, ha="right", transform=a.transAxes)
    a.text(0.99, y, f"{sc4[g]:.2f}", fontsize=12, color="#c0392b" if hot else INK, weight="bold" if hot else "normal", ha="right", transform=a.transAxes)
a.text(0.02, 0.22, "Example, NKG7: 33 of 3,599 counts -> 91.7 per 10,000\n-> log 4.53 -> 4.53 / 1.48 = 3.06\n(4 of the 2,000 genes are shown)", fontsize=10, color=INK2, transform=a.transAxes, va="top")
a.text(0.02, -0.02, "SLIT3 is almost never on in blood, so its usual\nspread is tiny (0.015). Because of this, just 1\ncount becomes 88.7, while the other genes are about 3.", fontsize=10.5, color="#c0392b", weight="bold", transform=a.transAxes, va="top")
# 3, 4 probabilities
for a, vals in [(axs[2], pred4), (axs[3], cal4)]:
    a.barh(cls4[::-1], vals[::-1], color=[GREY] * 4, height=0.55)
    for i, v in enumerate(vals[::-1]):
        a.text(v + 0.03, i, f"{v:.3f}", va="center", fontsize=11, color=INK)
    a.set_xlim(0, 1.25); a.set_xticks([0, 0.5, 1.0])
    a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=11)
axs[3].axvline(THR, color=INK, ls="--", lw=1.2)
axs[3].text(THR, 3.55, "threshold", fontsize=9, ha="center", color=INK)
# 5 decision
a = axs[4]; a.axis("off")
a.text(0.02, 0.86, f"Top answer: T cell ({cal4[0]:.3f})", fontsize=12, color=INK, transform=a.transAxes)
a.text(0.02, 0.76, f"Threshold to answer: {THR:.3f}", fontsize=12, color=INK, transform=a.transAxes)
a.text(0.02, 0.60, "Not sure (abstain)", fontsize=15, weight="bold", color=INK, transform=a.transAxes)
a.text(0.02, 0.50, "The dataset says this is an NK cell,\nso answering 'T cell' would have\nbeen wrong. Abstaining avoided\nthe error.", fontsize=11, color=INK2, transform=a.transAxes, va="top", linespacing=1.35)
for k in range(4):
    x = (axs[k].get_position().x1 + axs[k + 1].get_position().x0) / 2
    fig.text(x, 0.55, "→", fontsize=26, color="#8c8c8c", ha="center", va="center")
fig.text(0.02, 0.0, "Blue = T-cell marker (CD3D); orange = NK-cell markers (NKG7, KLRF1; *NKG7 is also on in some killer T cells); "
         "grey = SLIT3, a gene rarely expressed in blood. Logistic regression (main model).",
         fontsize=10, color=INK2)
fig.savefig("figures/fig_one_cell_five_stages.png", dpi=220, bbox_inches="tight", facecolor="white")
fig.savefig("figures/fig_one_cell_five_stages.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- figure 5: same cell, three models (appendix)
# Cell 2 (NYGC test donor, dataset label NK). Numbers from the notebook cell after Section 8
# (results/worked_examples_three_models.csv); RF/MLP refit on the baseline split for this example.
mods5 = [
    dict(m="Logistic regression", how="weighted sum of genes -> scores", T=1.608, thr=0.9708,
         top="T cell", before=0.5601, after=0.5340, dec="Not sure (abstain)", note="avoided a wrong answer"),
    dict(m="Random forest", how="200 trees vote -> vote share", T=0.247, thr=0.8988,
         top="NK cell", before=0.9429, after=1.0000, dec="Labeled NK cell", note="correct"),
    dict(m="MLP (small neural net)", how="one hidden layer, 128 units", T=1.916, thr=0.9790,
         top="NK cell", before=0.9868, after=0.8730, dec="Not sure (abstain)", note="was right, but held back"),
]
fig, ax = plt.subplots(figsize=(16, 6.2))
ax.set_xlim(0, 16); ax.set_ylim(0, 6.2); ax.axis("off")
ax.add_patch(plt.Rectangle((0.15, 0.55), 4.0, 5.2, fc="#f6f6f6", ec="none"))
ax.text(0.35, 5.4, "Steps 1-2 (all models)", fontsize=12.5, weight="bold", color=INK)
ax.text(2.35, 4.85, "1  Raw", fontsize=10.5, weight="bold", color=INK, ha="right")
ax.text(3.95, 4.85, "2  Input", fontsize=10.5, weight="bold", color=INK, ha="right")
for i, (g, c, n) in enumerate([("CD3D", 0, 0.00), ("NKG7", 33, 4.53), ("GNLY", 27, 4.33), ("KLRF1", 4, 2.49)]):
    yy = 4.4 - i * 0.4
    ax.text(0.45, yy, g, fontsize=11, color=BLUE if g == "CD3D" else ORANGE, weight="bold")
    ax.text(2.35, yy, f"{c}", fontsize=11, color=INK, ha="right")
    ax.text(3.95, yy, f"{n:.2f}", fontsize=11, color=INK, ha="right")
ax.text(0.35, 2.55, "Input = rescale each cell to\n10,000, log, keep 2,000\nmost variable genes,\nstandardize", fontsize=10, color=INK2, va="top")
ax.text(0.35, 0.95, "dataset label: NK cell", fontsize=11, color=INK, weight="bold")
heads5 = [(4.8, "Model"), (7.7, "3  Prediction"), (10.5, "4  Calibrated"), (13.5, "5  Decision")]
for x, t in heads5:
    ax.text(x, 5.4, t, fontsize=12, weight="bold", color=INK)
ax.plot([4.8, 15.9], [5.1, 5.1], color=GRID, lw=1.2)
bw = 2.3
for i, r in enumerate(mods5):
    y = 4.3 - i * 1.5
    ax.text(4.8, y + 0.15, r["m"], fontsize=12, weight="bold", color=INK, va="center")
    ax.text(4.8, y - 0.25, r["how"], fontsize=9.5, color=INK2, va="center")
    col = ORANGE if r["top"] == "NK cell" else BLUE
    for x0, v, lab in [(7.7, r["before"], f"{r['top']}  {r['before']:.3f}"), (10.5, r["after"], f"{r['top']}  {r['after']:.3f}   (T = {r['T']:.2f})")]:
        ax.add_patch(plt.Rectangle((x0, y - 0.17), bw, 0.34, fc="#efefef", ec="none"))
        ax.add_patch(plt.Rectangle((x0, y - 0.17), bw * v, 0.34, fc=col, ec="none"))
        ax.text(x0, y + 0.38, lab, fontsize=10.5, color=INK, va="center")
    ax.plot([10.5 + bw * r["thr"]] * 2, [y - 0.3, y + 0.25], color=INK, ls="--", lw=1.2)
    ax.text(10.5 + bw * r["thr"], y - 0.45, f"threshold {r['thr']:.3f}", fontsize=8.5, color=INK, ha="center", va="center")
    ax.text(13.5, y + 0.12, r["dec"], fontsize=12, weight="bold", color=INK, va="center")
    ax.text(13.5, y - 0.25, r["note"], fontsize=10, color=INK2, va="center")
    if i < 2:
        ax.plot([4.8, 15.9], [y - 0.72, y - 0.72], color=GRID, lw=0.8)
ax.text(4.8, 0.35, "Blue = T cell, orange = NK cell. T and the threshold are set on held-out donor P1, separately for each model.\n"
        "T > 1 lowers confidence; T < 1 raises it.", fontsize=9.5, color=INK2, va="center")
fig.savefig("figures/fig_one_cell_three_models.png", dpi=220, bbox_inches="tight", facecolor="white")
fig.savefig("figures/fig_one_cell_three_models.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)
