"""Headline result at 20% as three SEPARATE slide images (transparent PNG + PDF each).

usage: python -I fig_slide_headline_parts.py DATA_DIR REVIEWS_JSON OUT_DIR EXAMPLE_ID
  headline_confusion   predicted @20% vs generated (human) count
  headline_baselines   exact count + correct/failed accuracy vs baselines
  headline_example     one caught failure: predicted peaks @20% + final image + numbers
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
                     "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
INK, INK2, RULE = S.INK, S.INK2, "#d9d8d3"
RD = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
P = np.load(os.path.join(out, "probe_centers_predictions_block20_020.npz"))
res = json.load(open(os.path.join(out, "probe_centers_results_block20_020.json")))
base = json.load(open(os.path.join(out, "probe_results.json")))
hum, pred = P["human"], P["count"].astype(int)
d = os.path.join(out, "slide_results")
os.makedirs(d, exist_ok=True)


def save(fig, name):
    fig.savefig(os.path.join(d, f"{name}.png"), transparent=True)
    fig.savefig(os.path.join(d, f"{name}.pdf"), transparent=True)
    plt.close(fig)


# ---------------- 1. confusion ----------------
labs = ["≤2", "3", "4", "5", "6", "7", "≥8"]


def b(v):
    return 0 if v <= 2 else 6 if v >= 8 else v - 2


M = np.zeros((7, 7))
for h, p in zip(hum, pred):
    M[b(h), b(p)] += 1
Pn = M / np.maximum(M.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(3.3, 3.1))
ax.set_xlim(-0.5, 6.5); ax.set_ylim(6.5, -0.5)
for i in range(7):
    for j in range(7):
        diag = i == j
        alpha = 0.12 + 0.88 * min(Pn[i, j] / 0.8, 1) if M[i, j] else 0
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=S.BLUE if diag else S.ORANGE, alpha=alpha, ec="none"))
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="white", lw=1.3))
        if M[i, j]:
            ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=8.5,
                    fontweight="semibold" if diag else None, color="white" if alpha > 0.55 else INK)
ax.set_xticks(range(7), labs, fontsize=9)
ax.set_yticks(range(7), labs, fontsize=9)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Predicted count at 20%", fontsize=10, color=INK)
ax.set_ylabel("Generated count (human)", fontsize=10, color=INK)
save(fig, "headline_confusion")

# ---------------- 2. baselines ----------------
groups = [
    ("Exact count", [("generated = requested", base["assume_target_count_exact_vs_human"], "#c9c8c2"),
                     ("center-peak CNN", res["count_exact_vs_human"], S.BLUE)]),
    ("Correct / failed", [("prompt only", base["methods"]["prompt_only"]["correctness_acc"], "#c9c8c2"),
                          ("center-peak CNN", res["correctness_acc"], S.BLUE)]),
]
fig, ax = plt.subplots(figsize=(2.9, 2.9))
ax.set_xlim(0, 1.3); ax.set_ylim(0, 4.6); ax.axis("off")
y = 4.5
for title, items in groups:
    ax.text(0, y, title, fontsize=11, fontweight="semibold", color=INK, va="top")
    y -= 0.45
    for name, v, col in items:
        ax.text(0, y, name, va="top", fontsize=9, color=INK2)
        ax.add_patch(Rectangle((0, y - 0.62), v, 0.3, fc=col, ec="none"))
        ax.text(v + 0.04, y - 0.47, f"{v*100:.0f}%", va="center", fontsize=11,
                fontweight="semibold" if col == S.BLUE else None, color=INK)
        y -= 0.8
    y -= 0.2
save(fig, "headline_baselines")

# ---------------- 3. example ----------------
k = list(P["ids"]).index(ex)
r = RD[ex]
fig = plt.figure(figsize=(3.0, 2.45))
t = 0.46
a = fig.add_axes([0.0, 0.42, t, t * 3.0 / 2.45])
hm = P["heat_pred"][k]
py, px = np.where(P["peaks"][k])
a.imshow(hm, cmap="magma", vmin=0, vmax=max(0.3, hm.max()), interpolation="bilinear")
a.scatter(px, py, s=40, facecolors="none", edgecolors="#4fd1ff", linewidths=1.2)
a.set_xlim(-0.5, 47.5); a.set_ylim(47.5, -0.5); a.set_xticks([]); a.set_yticks([])
a.set_title("peaks at 20%", fontsize=8.5, color=INK2, pad=3)
a2 = fig.add_axes([0.53, 0.42, t, t * 3.0 / 2.45])
im = Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB")
a2.imshow(np.asarray(im.resize((300, 300), Image.LANCZOS))); a2.set_xticks([]); a2.set_yticks([])
for sp in a2.spines.values():
    sp.set_color(RULE)
a2.set_title("final image", fontsize=8.5, color=INK2, pad=3)
for i, (lab, v, col) in enumerate([("asked for", r["target_count"], INK), ("predicted at 20%", pred[k], S.BLUE),
                                   ("generated", r["observed_count"], S.ORANGE)]):
    yy = 0.31 - i * 0.12
    fig.text(0.0, yy, lab, fontsize=9.5, color=INK2, va="center")
    fig.text(0.72, yy, str(v), fontsize=12.5, color=col, fontweight="semibold", va="center")
save(fig, "headline_example")
print("ok")
