"""Denser headline visuals at 20% (separate transparent PNG + PDF each).

usage: python -I fig_slide_dense.py DATA_DIR REVIEWS_JSON OUT_DIR
  headline_by_count      exact-count accuracy by requested count, CNN vs "generated = requested"
  headline_caught_grid   12 failed generations whose count the CNN got right at 20%
  headline_misses_grid   8 generations where the CNN's count was wrong
Tiles: final image with an inset of the predicted 20% peak heatmap; label asked / predicted / generated.
Examples are chosen deterministically (spread over classes), not cherry-picked by hand.
"""
import json
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

data, rev, out = sys.argv[1:4]
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
INK, INK2, RULE = S.INK, S.INK2, "#d9d8d3"
RD = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
P = np.load(os.path.join(out, "probe_centers_predictions_block20_020.npz"))
ids = list(P["ids"])
hum, pred, tgt, cor, cls = P["human"], P["count"].astype(int), P["target"], P["correct"], P["cls"]
CLASSES = ["apple", "backpack", "book", "bottle", "cat", "chair", "cup", "dog", "toy car", "umbrella"]
d = os.path.join(out, "slide_results")


def save(fig, name):
    fig.savefig(os.path.join(d, f"{name}.png"), transparent=True)
    fig.savefig(os.path.join(d, f"{name}.pdf"), transparent=True)
    plt.close(fig)


# ---------------- by requested count ----------------
fig, ax = plt.subplots(figsize=(3.6, 2.6))
groups = [3, 4, 5, 6, "all"]
x = np.arange(len(groups))
for o, (name, ok, col) in zip([-0.19, 0.19], [("generated = requested", hum == tgt, "#c9c8c2"),
                                              ("center-peak CNN", pred == hum, S.BLUE)]):
    v = [ok[tgt == g].mean() if g != "all" else ok.mean() for g in groups]
    bars = ax.bar(x + o, v, width=0.36, color=col, label=name)
    for xi, vi in zip(x + o, v):
        ax.text(xi, vi + 0.02, f"{vi*100:.0f}", ha="center", va="bottom", fontsize=7.5,
                color=INK, fontweight="semibold" if col == S.BLUE else None)
ax.axvline(3.5, color=RULE, lw=0.8)
ax.set_xticks(x, [str(g) for g in groups], fontsize=9.5)
ax.set_xlabel("Requested count", fontsize=9.5, color=INK)
ax.set_ylabel("Exact count (%)", fontsize=9.5, color=INK)
ax.set_ylim(0, 1.08); ax.set_yticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"], fontsize=8.5)
for s_ in ["top", "right"]:
    ax.spines[s_].set_visible(False)
ax.spines["left"].set_color(RULE); ax.spines["bottom"].set_color(RULE)
ax.tick_params(length=0)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5,
          handlelength=1.2, columnspacing=1.0)
save(fig, "headline_by_count")


# ---------------- tile grids ----------------
def pick(mask, n, prefer_diff=True):
    """Spread picks across classes; within a class prefer larger |generated - requested|."""
    idx = np.where(mask)[0]
    by = {c: sorted(idx[cls[idx] == c], key=lambda i: (-abs(int(hum[i]) - int(tgt[i])) if prefer_diff else 0, ids[i]))
          for c in range(10)}
    outl, round_ = [], 0
    while len(outl) < n and any(round_ < len(v) for v in by.values()):
        for c in range(10):
            if round_ < len(by[c]) and len(outl) < n:
                outl.append(by[c][round_])
        round_ += 1
    return outl


def tile(ax, i):
    r = RD[ids[i]]
    im = Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB")
    ax.imshow(np.asarray(im.resize((260, 260), Image.LANCZOS)), extent=(0, 1, 1, 0))
    ax.set_xlim(0, 1); ax.set_ylim(1, 0)
    ins = ax.inset_axes([0.64, 0.02, 0.34, 0.34])
    hm = P["heat_pred"][i]
    py, px = np.where(P["peaks"][i])
    ins.imshow(hm, cmap="magma", vmin=0, vmax=max(0.3, hm.max()), interpolation="bilinear")
    ins.scatter(px, py, s=5, facecolors="none", edgecolors="#4fd1ff", linewidths=0.6)
    ins.set_xlim(-0.5, 47.5); ins.set_ylim(47.5, -0.5)
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_color("white"); sp.set_linewidth(0.8)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(RULE)
    right = pred[i] == hum[i]
    ax.text(0.5, -0.04, f"asked {r['target_count']}  ·  got {r['observed_count']}", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.5, color=INK)
    ax.text(0.5, -0.19, f"predicted {pred[i]}", transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
            color=S.BLUE if right else S.ORANGE, fontweight="semibold")


def grid(sel, ncol, name):
    nrow = int(np.ceil(len(sel) / ncol))
    t = 1.0
    fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * t + (ncol - 1) * 0.08, nrow * (t + 0.38)),
                            gridspec_kw=dict(wspace=0.08, hspace=0.42))
    axs = np.atleast_2d(axs)
    for a in axs.ravel():
        a.axis("off")
    for a, i in zip(axs.ravel(), sel):
        a.axis("on")
        tile(a, i)
    save(fig, name)
    return [ids[i] for i in sel]


caught = pick((~cor) & (pred == hum), 12)
missed = pick(pred != hum, 8, prefer_diff=False)
print("caught:", grid(caught, 4, "headline_caught_grid"))
print("missed:", grid(missed, 4, "headline_misses_grid"))
print(f"caught failures overall: {((~cor) & (pred == hum)).sum()} of {(~cor).sum()} failed generations; "
      f"CNN wrong on {(pred != hum).sum()} of {len(pred)}")
