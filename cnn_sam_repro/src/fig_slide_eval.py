"""Slide graphic (8 x 3.5 in): evaluation protocol, built around real generations. Methods only.

usage: python -I fig_slide_eval.py DATA_DIR REVIEWS_JSON OUT_DIR
Numbers come from OUT_DIR/splits/ so the graphic matches the exported CV splits.
"""
import csv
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
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "savefig.dpi": 300})
INK, INK2, RULE = S.INK, S.INK2, "#d9d8d3"
TEST, TRAIN, VAL = S.BLUE, "#c9c8c2", "#e8e7e2"

R = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
rows = list(csv.DictReader(open(os.path.join(out, "splits", "folds.csv"), encoding="utf-8")))
excl = list(csv.DictReader(open(os.path.join(out, "splits", "excluded.csv"), encoding="utf-8")))
longr = list(csv.DictReader(open(os.path.join(out, "splits", "splits_long.csv"), encoding="utf-8")))
N, NX = len(rows), len(excl)
n_cor = sum(r["annotation_status"] == "correct" for r in rows)
roles0 = Counter(r["role"] for r in longr if r["fold"] == "0")
n_tr, n_va, n_te = roles0["train"], roles0["val"], roles0["test"]

# mosaic: 10 evaluated generations (mixed classes, successes and failures) + 2 excluded
MOSAIC = ["0229", "0010", "0222", "0167", "0203", "0007", "0279", "0067", "0244", "0215", "0025", "0017"]
EXAMPLE = "0010"   # bottle: requested 5, human 3


def thumb(sid, px=220):
    im = Image.open(os.path.join(data, "images", *R[sid]["image_path"].split("/"))).convert("RGB")
    return np.asarray(im.resize((px, px), Image.LANCZOS))


FW, FH = 8.0, 3.5
fig = plt.figure(figsize=(FW, FH))


def ax_in(x, y, w, h):
    a = fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    a.set_xticks([]); a.set_yticks([])
    return a


def head(x, y, t):
    fig.text(x / FW, y / FH, t, fontsize=11.5, fontweight="semibold", color=INK, va="top")


# ---------------- 1. generations ----------------
head(0.1, 3.42, "Generated images")
cols, rws, tile, g = 4, 3, 0.55, 0.05
x0, ytop = 0.1, 3.0
for i, sid in enumerate(MOSAIC):
    c, rr = i % cols, i // cols
    a = ax_in(x0 + c * (tile + g), ytop - (rr + 1) * tile - rr * g, tile, tile)
    unc = R[sid]["annotation_status"] == "uncertain"
    im = thumb(sid)
    if unc:
        im = (im.astype(float) * 0.35 + 255 * 0.65).astype(np.uint8)
        a.plot([0, 1], [0, 1], transform=a.transAxes, color=S.ORANGE, lw=1.2)
        a.plot([0, 1], [1, 0], transform=a.transAxes, color=S.ORANGE, lw=1.2)
    a.imshow(im)
    for sp in a.spines.values():
        sp.set_color(S.ORANGE if unc else RULE); sp.set_linewidth(1.0)
mw = cols * tile + (cols - 1) * g
ycap = ytop - rws * tile - (rws - 1) * g - 0.12
fig.text(0.1 / FW, ycap / FH, f"{N + NX} generated \u00b7 {NX} unverifiable removed",
         fontsize=8.5, color=INK2, va="top")
fig.text(0.1 / FW, (ycap - 0.24) / FH, f"{N} evaluated ({n_cor} correct, {N - n_cor} failed)",
         fontsize=9.5, color=INK, va="top")

# ---------------- 2. folds ----------------
x2 = 0.1 + mw + 0.42
head(x2, 3.42, "5-fold cross-validation")
fig.text(x2 / FW, 3.12 / FH, "stratified by class × requested count", fontsize=8.5, color=INK2, va="top")
gx, gw = x2 + 0.28, 1.95
row_h, gap = 0.27, 0.1
top = 2.55
seg = gw / 5
a = fig.add_axes([0, 0, 1, 1], zorder=-1)
a.set_xlim(0, FW); a.set_ylim(0, FH); a.axis("off")
for f in range(5):
    y = top - f * (row_h + gap)
    a.text(gx - 0.08, y + row_h / 2, f"{f + 1}", ha="right", va="center", fontsize=8.5, color=INK2)
    for s in range(5):
        a.add_patch(Rectangle((gx + s * seg, y), seg, row_h, fc=TEST if s == f else TRAIN, ec="white", lw=1.4))
    vs = (f + 1) % 5
    a.add_patch(Rectangle((gx + vs * seg + seg * 0.5, y), seg * 0.5, row_h, fc=VAL, ec="white", lw=1.4))
ly = top - 4 * (row_h + gap) - 0.3
for lx, (c, t) in zip([gx, gx + 0.74, gx + 1.34],
                      [(TRAIN, f"train {n_tr}"), (VAL, f"val {n_va}"), (TEST, f"test {n_te}")]):
    a.add_patch(Rectangle((lx, ly - 0.06), 0.14, 0.12, fc=c, ec="none"))
    a.text(lx + 0.19, ly, t, va="center", fontsize=8.5, color=INK)
a.text(gx, ly - 0.28, "each image is tested exactly once", va="center", fontsize=8.5, color=INK2)

# ---------------- 3. scoring, on a real example ----------------
x3 = gx + gw + 0.42
head(x3, 3.42, "Scoring")
fig.text(x3 / FW, 3.12 / FH, "against the human count", fontsize=8.5, color=INK2, va="top")
r = R[EXAMPLE]
ai = ax_in(x3, 1.82, 1.05, 1.05)
ai.imshow(thumb(EXAMPLE, 300))
for sp in ai.spines.values():
    sp.set_color(RULE)
tx = x3 + 1.17
for i, (k_, v_) in enumerate([("requested", str(r["target_count"])), ("human count", str(r["observed_count"]))]):
    fig.text(tx / FW, (2.72 - i * 0.48) / FH, k_, fontsize=8.5, color=INK2, va="center")
    fig.text(tx / FW, (2.5 - i * 0.48) / FH, v_, fontsize=13, color=INK, va="center", fontweight="semibold")
fig.text(x3 / FW, 1.6 / FH, "Exact count", fontsize=9.5, color=TEST, fontweight="semibold", va="top")
fig.text(x3 / FW, 1.37 / FH, "predicted = human count?", fontsize=8.5, color=INK, va="top")
fig.text(x3 / FW, 0.98 / FH, "Failure detection", fontsize=9.5, color=TEST, fontweight="semibold", va="top")
fig.text(x3 / FW, 0.75 / FH, "flagged whenever the human\ncount ≠ requested?", fontsize=8.5,
         color=INK, va="top", linespacing=1.15)

# thin separators instead of boxes
for xs in [x2 - 0.22, x3 - 0.22]:
    a.plot([xs, xs], [0.15, 3.35], color=RULE, lw=0.8)

d = os.path.join(out, "slide_eval")
os.makedirs(d, exist_ok=True)
fig.savefig(os.path.join(d, "slide_evaluation.png"), transparent=True)
fig.savefig(os.path.join(d, "slide_evaluation.pdf"), transparent=True)
print("ok", N, NX, n_cor, n_tr, n_va, n_te)
