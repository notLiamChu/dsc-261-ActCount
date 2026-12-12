"""Per-class exact-count accuracy at 20% (separate transparent PNG + PDF), with a thumbnail per class.

usage: python -I fig_slide_by_class.py DATA_DIR REVIEWS_JSON OUT_DIR
Horizontal bars sorted by CNN accuracy; grey tick = "generated = requested" baseline; n per class.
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
hum, pred, tgt, cls = P["human"], P["count"].astype(int), P["target"], P["cls"]
CLASSES = ["apple", "backpack", "book", "bottle", "cat", "chair", "cup", "dog", "toy car", "umbrella"]
acc = np.array([np.mean(pred[cls == c] == hum[cls == c]) for c in range(10)])
basel = np.array([np.mean(hum[cls == c] == tgt[cls == c]) for c in range(10)])
n = np.array([(cls == c).sum() for c in range(10)])
order = np.argsort(acc)                       # worst at bottom after invert

# a representative correct-count thumbnail per class (first correct prediction with requested 4)
thumb_id = {}
for c in range(10):
    cand = [i for i in range(len(ids)) if cls[i] == c and pred[i] == hum[i] and tgt[i] == 4] or \
           [i for i in range(len(ids)) if cls[i] == c]
    thumb_id[c] = ids[cand[0]]

fig, ax = plt.subplots(figsize=(3.9, 3.6))
y = np.arange(10)
for yi, c in zip(y, order[::-1]):
    col = S.BLUE if acc[c] >= 0.75 else S.ORANGE
    ax.barh(yi, acc[c], height=0.62, color=col)
    ax.plot([basel[c], basel[c]], [yi - 0.38, yi + 0.38], color=INK, lw=1.6, solid_capstyle="butt")
    ax.text(acc[c] - 0.015, yi, f"{acc[c]*100:.0f}%", ha="right", va="center", fontsize=8.5, color="white",
            fontweight="semibold")
    ax.text(1.02, yi, f"n={n[c]}", ha="left", va="center", fontsize=7.5, color=INK2)
    im = Image.open(os.path.join(data, "images", *RD[thumb_id[c]]["image_path"].split("/"))).convert("RGB")
    ins = ax.inset_axes([-0.115, yi - 0.42, 0.1, 0.84], transform=ax.get_yaxis_transform())
    ins.imshow(np.asarray(im.resize((120, 120), Image.LANCZOS)))
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_color(RULE); sp.set_linewidth(0.6)
ax.set_yticks(y, [S.pretty(CLASSES[c]) for c in order[::-1]], fontsize=9.5)
ax.set_ylim(9.6, -0.6)
ax.set_xlim(0, 1.0)
ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"], fontsize=8.5)
ax.set_xlabel("Exact count at 20% (%)", fontsize=9.5, color=INK)
ax.tick_params(axis="y", length=0, pad=40)
ax.tick_params(axis="x", length=0)
for s_ in ["top", "right", "left"]:
    ax.spines[s_].set_visible(False)
ax.spines["bottom"].set_color(RULE)
ax.xaxis.grid(True, color=RULE, lw=0.5); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=S.BLUE, label="center-peak CNN"),
                   Line2D([], [], color=INK, lw=1.6, label="generated = requested")],
          loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=8.5,
          handlelength=1.2, columnspacing=1.2)
d = os.path.join(out, "slide_results")
fig.savefig(os.path.join(d, "headline_by_class.png"), transparent=True)
fig.savefig(os.path.join(d, "headline_by_class.pdf"), transparent=True)
for c in order[::-1]:
    print(f"{CLASSES[c]:9s} cnn {acc[c]*100:5.1f}  baseline {basel[c]*100:5.1f}  n {n[c]}")
