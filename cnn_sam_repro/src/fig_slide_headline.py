"""Slide graphic (8 x 3.6 in): headline result of the center-peak CNN at 20% denoising.

usage: python -I fig_slide_headline.py DATA_DIR REVIEWS_JSON OUT_DIR EXAMPLE_ID
Uses the timestep-sweep run (probe_centers_*_block20_020) so numbers match the time-course
and Molmo slides.
"""
import json
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

data, rev, out, ex = sys.argv[1:5]
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "savefig.dpi": 300})
INK, INK2, RULE = S.INK, S.INK2, "#d9d8d3"
RD = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
P = np.load(os.path.join(out, "probe_centers_predictions_block20_020.npz"))
res = json.load(open(os.path.join(out, "probe_centers_results_block20_020.json")))
base = json.load(open(os.path.join(out, "probe_results.json")))
hum, pred = P["human"], P["count"].astype(int)

FW, FH = 8.0, 3.6
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
bg.set_xlim(0, FW); bg.set_ylim(0, FH); bg.axis("off")


def head(x, y, t, sub=None):
    fig.text(x / FW, y / FH, t, fontsize=11.5, fontweight="semibold", color=INK, va="top")
    if sub:
        fig.text(x / FW, (y - 0.27) / FH, sub, fontsize=8.5, color=INK2, va="top")


# ---------------- 1. predicted vs generated ----------------
labs = ["≤2", "3", "4", "5", "6", "7", "≥8"]


def b(v):
    return 0 if v <= 2 else 6 if v >= 8 else v - 2


M = np.zeros((7, 7))
for h, p in zip(hum, pred):
    M[b(h), b(p)] += 1
Pn = M / np.maximum(M.sum(1, keepdims=True), 1)
head(0.1, 3.5, "Predicted at 20% vs. generated", f"{len(hum)} test images, 5-fold cross-validation")
ax = fig.add_axes([0.55 / FW, 0.55 / FH, 2.45 / FW, 2.3 / FH])
ax.set_xlim(-0.5, 6.5); ax.set_ylim(6.5, -0.5)
for i in range(7):
    for j in range(7):
        v = Pn[i, j]
        diag = i == j
        alpha = 0.12 + 0.88 * min(v / 0.8, 1) if M[i, j] else 0
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=S.BLUE if diag else S.ORANGE, alpha=alpha, ec="none"))
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="white", lw=1.3))
        if M[i, j]:
            ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=8 if not diag else 8.5,
                    fontweight="semibold" if diag else None, color="white" if alpha > 0.55 else INK)
ax.set_xticks(range(7), labs, fontsize=8.5)
ax.set_yticks(range(7), labs, fontsize=8.5)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Predicted count", fontsize=9, color=INK, labelpad=3)
ax.set_ylabel("Generated count (human)", fontsize=9, color=INK, labelpad=3)

# ---------------- 2. against baselines ----------------
x2 = 3.45
bg.plot([x2 - 0.2, x2 - 0.2], [0.15, 3.45], color=RULE, lw=0.8)
head(x2, 3.5, "Against baselines", f"{res['fail_recall']*100:.0f}% of failed generations flagged")
groups = [
    ("Exact count", [("generated = requested", base["assume_target_count_exact_vs_human"], "#c9c8c2"),
                     ("center-peak CNN", res["count_exact_vs_human"], S.BLUE)]),
    ("Correct / failed", [("prompt only", base["methods"]["prompt_only"]["correctness_acc"], "#c9c8c2"),
                          ("center-peak CNN", res["correctness_acc"], S.BLUE)]),
]
bw = 1.25
y = 2.98
for title, items in groups:
    bg.text(x2, y, title, fontsize=9.5, fontweight="semibold", color=INK, va="top")
    y -= 0.34
    for name, v, col in items:
        bg.text(x2, y, name, va="top", fontsize=8, color=INK2)
        bg.add_patch(Rectangle((x2, y - 0.4), bw * v, 0.2, fc=col, ec="none"))
        bg.text(x2 + bw * v + 0.06, y - 0.3, f"{v*100:.0f}%", va="center", fontsize=10,
                fontweight="semibold" if col == S.BLUE else None, color=INK)
        y -= 0.47
    y -= 0.1

# ---------------- 3. caught early ----------------
x3 = 5.45
bg.plot([x3 - 0.2, x3 - 0.2], [0.15, 3.45], color=RULE, lw=0.8)
head(x3, 3.5, "Caught at 20%")
k = list(P["ids"]).index(ex)
r = RD[ex]
t = 1.12
a = fig.add_axes([x3 / FW, 1.62 / FH, t / FW, t / FH])
hm = P["heat_pred"][k]
py, px = np.where(P["peaks"][k])
a.imshow(hm, cmap="magma", vmin=0, vmax=max(0.3, hm.max()), interpolation="bilinear")
a.scatter(px, py, s=40, facecolors="none", edgecolors="#4fd1ff", linewidths=1.2)
a.set_xlim(-0.5, 47.5); a.set_ylim(47.5, -0.5)
a.set_xticks([]); a.set_yticks([])
fig.text((x3 + t / 2) / FW, 1.52 / FH, "predicted peaks @ 20%", fontsize=7.5, color=INK2, ha="center", va="top")
a2 = fig.add_axes([(x3 + t + 0.12) / FW, 1.62 / FH, t / FW, t / FH])
im = Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB")
a2.imshow(np.asarray(im.resize((260, 260), Image.LANCZOS)))
a2.set_xticks([]); a2.set_yticks([])
for sp in a2.spines.values():
    sp.set_color(RULE)
fig.text((x3 + t * 1.5 + 0.12) / FW, 1.52 / FH, "final image", fontsize=7.5, color=INK2, ha="center", va="top")
rows = [("asked for", str(r["target_count"]), INK), ("predicted at 20%", str(pred[k]), S.BLUE),
        ("generated", str(r["observed_count"]), S.ORANGE)]
for i, (lab, v, col) in enumerate(rows):
    yy = 1.0 - i * 0.3
    fig.text(x3 / FW, yy / FH, lab, fontsize=9, color=INK2, va="center")
    fig.text((x3 + 1.5) / FW, yy / FH, v, fontsize=12, color=col, fontweight="semibold", va="center")

d = os.path.join(out, "slide_results")
os.makedirs(d, exist_ok=True)
fig.savefig(os.path.join(d, "slide_headline_20pct.png"), transparent=True)
fig.savefig(os.path.join(d, "slide_headline_20pct.pdf"), transparent=True)
print("example", ex, "req", r["target_count"], "pred", pred[k], "human", r["observed_count"])
