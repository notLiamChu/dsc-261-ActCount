"""Slide graphic (8 x 3.6 in): requested vs generated object count (human labels, all 600).

usage: python -I fig_slide_requested.py DATA_DIR REVIEWS_JSON OUT_DIR ID ID ID
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

data, rev, out = sys.argv[1:4]
examples = sys.argv[4:7]
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "savefig.dpi": 300})
INK, INK2, RULE = S.INK, S.INK2, "#d9d8d3"
R = json.load(open(rev, encoding="utf-8"))
RD = {r["id"]: r for r in R}

FW, FH = 8.0, 3.6
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
bg.set_xlim(0, FW); bg.set_ylim(0, FH); bg.axis("off")


def head(x, y, t, sub=None):
    fig.text(x / FW, y / FH, t, fontsize=11.5, fontweight="semibold", color=INK, va="top")
    if sub:
        fig.text(x / FW, (y - 0.27) / FH, sub, fontsize=8.5, color=INK2, va="top")


# ---------------- 1. requested x generated grid ----------------
cols = ["≤2", "3", "4", "5", "6", "7", "≥8", "?"]


def colkey(o):
    return "?" if o is None else "≤2" if o <= 2 else "≥8" if o >= 8 else str(o)


C = Counter((r["target_count"], colkey(r["observed_count"])) for r in R)
reqs = [3, 4, 5, 6]
T = np.array([[C[(k, c)] for c in cols] for k in reqs], float)
P = T / T.sum(1, keepdims=True)
head(0.1, 3.5, "Requested vs. generated", "% of generations per requested count (n = 150 each)")
ax = fig.add_axes([0.55 / FW, 0.55 / FH, 3.05 / FW, 2.25 / FH])
ax.imshow(np.zeros_like(P), cmap="Greys", vmin=0, vmax=1, aspect="auto")
for i, k in enumerate(reqs):
    for j, c in enumerate(cols):
        v = P[i, j]
        diag = c == str(k)
        alpha = 0.12 + 0.88 * min(v / 0.8, 1) if v > 0 else 0
        base = S.BLUE if diag else ("#a3a29c" if c == "?" else S.ORANGE)
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=base, alpha=alpha if v > 0 else 0, ec="none"))
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="white", lw=1.5))
        if v >= 0.005:
            ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=8.5 if not diag else 9.5,
                    fontweight="semibold" if diag else None,
                    color="white" if alpha > 0.55 else INK)
ax.set_xticks(range(len(cols)), cols, fontsize=9)
ax.set_yticks(range(4), [str(k) for k in reqs], fontsize=9.5)
ax.set_xlim(-0.5, len(cols) - 0.5); ax.set_ylim(3.5, -0.5)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Generated count (human)", fontsize=9, color=INK, labelpad=4)
ax.set_ylabel("Requested", fontsize=9, color=INK, labelpad=4)
ax.axvline(len(cols) - 1.5, color="white", lw=4)
fig.text((0.55 + 3.05) / FW, 0.13 / FH, "? = unverifiable", fontsize=7.5, color=INK2, ha="right", va="bottom")

# ---------------- 2. success rate ----------------
x2 = 3.95
bg.plot([x2 - 0.2, x2 - 0.2], [0.15, 3.45], color=RULE, lw=0.8)
head(x2, 3.5, "Correct count", "% of generations")
sr = [np.mean([r["annotation_status"] == "correct" for r in R if r["target_count"] == k]) for k in reqs]
axb = fig.add_axes([(x2 + 0.05) / FW, 0.55 / FH, 1.45 / FW, 2.25 / FH])
axb.bar(range(4), sr, color=S.BLUE, width=0.62)
for i, v in enumerate(sr):
    axb.text(i, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=9.5, fontweight="semibold", color=INK)
axb.set_xticks(range(4), [str(k) for k in reqs], fontsize=9.5)
axb.set_xlabel("Requested count", fontsize=9, color=INK, labelpad=4)
axb.set_ylim(0, 1.0); axb.set_yticks([])
for s_ in ["top", "right", "left"]:
    axb.spines[s_].set_visible(False)
axb.spines["bottom"].set_color(RULE)
axb.tick_params(length=0)

# ---------------- 3. examples ----------------
x3 = 5.75
bg.plot([x3 - 0.2, x3 - 0.2], [0.15, 3.45], color=RULE, lw=0.8)
head(x3, 3.5, "Typical misses")
tile = 0.88
for i, sid in enumerate(examples):
    r = RD[sid]
    y = 2.98 - (i + 1) * tile - i * 0.1
    a = fig.add_axes([x3 / FW, y / FH, tile / FW, tile / FH])
    im = Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB")
    a.imshow(np.asarray(im.resize((260, 260), Image.LANCZOS)))
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color(RULE)
    tx = x3 + tile + 0.14
    fig.text(tx / FW, (y + tile * 0.66) / FH, f"asked for {r['target_count']}", fontsize=9, color=INK2, va="center")
    fig.text(tx / FW, (y + tile * 0.34) / FH, f"got {r['observed_count']}", fontsize=13, color=S.ORANGE,
             fontweight="semibold", va="center")
    fig.text(tx / FW, (y + tile * 0.08) / FH, S.pretty(r["object_class"]), fontsize=8, color=INK2, va="center")

d = os.path.join(out, "slide_results")
os.makedirs(d, exist_ok=True)
fig.savefig(os.path.join(d, "slide_requested_vs_generated.png"), transparent=True)
fig.savefig(os.path.join(d, "slide_requested_vs_generated.pdf"), transparent=True)
print("success by requested:", [round(float(v), 3) for v in sr])
print("row %:", ascii({k: dict(zip(cols, np.round(P[i] * 100).astype(int).tolist())) for i, k in enumerate(reqs)}))
