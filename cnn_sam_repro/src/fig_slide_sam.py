"""Half-slide graphic: SAM 3 instance count vs human count.

usage: python -I fig_slide_sam.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_DIR ID ID ID ID
Slide-sized (6.67 x 5 in), sans-serif, large type. Writes slide_sam3_vs_human.{png,pdf}.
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

data, rev, sam, out = sys.argv[1:5]
show = sys.argv[5:9]
TAU, MA = 0.5, 0.005
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 11, "pdf.fonttype": 42, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "axes.spines.top": False, "axes.spines.right": False,
})
GOOD, BAD = S.BLUE, S.ORANGE
R = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
ids = json.load(open(os.path.join(data, "ids.json")))


def sam_count(sid, need_masks=False):
    d = np.load(os.path.join(sam, f"{sid}.npz"))
    g = d["grid48"].astype(np.float32)
    ok = (d["scores"] >= TAU) & (g.mean((1, 2)) >= MA)
    if not need_masks:
        return int(ok.sum())
    H, W = d["hw"]
    m = np.unpackbits(d["masks_bits"][ok], axis=1)[:, :H * W].reshape(-1, H, W).astype(bool)
    return int(ok.sum()), m, (H, W)


lab = [s for s in ids if R[s]["observed_count"] is not None]
hum = np.array([R[s]["observed_count"] for s in lab])
sc = np.array([sam_count(s) for s in lab])
exact = np.mean(sc == hum)
within1 = np.mean(np.abs(sc - hum) <= 1)

fig = plt.figure(figsize=(6.67, 5.0))
gs = fig.add_gridspec(2, 4, height_ratios=[1.55, 1.0], hspace=0.38, wspace=0.08,
                      left=0.02, right=0.98, top=0.80, bottom=0.03)

# ---- headline ----
fig.text(0.02, 0.975, "SAM 3 counts match human annotators", fontsize=17, fontweight="bold",
         va="top", color=S.INK)
fig.text(0.02, 0.905, f"{exact*100:.1f}% exact", fontsize=15, fontweight="bold", color=GOOD, va="top")
fig.text(0.21, 0.898, f"·   {within1*100:.1f}% within ±1   ·   n = {len(lab)} images",
         fontsize=12.5, color=S.INK2, va="top")

# ---- agreement matrix ----
ax = fig.add_subplot(gs[0, 0:2])
bins = list(range(1, 10))
lbl = ["≤1"] + [str(b) for b in bins[1:-1]] + ["≥9"]
M = np.zeros((9, 9))
for h, s in zip(np.clip(hum, 1, 9), np.clip(sc, 1, 9)):
    M[h - 1, s - 1] += 1
show_rows = [i for i in range(9) if M[i].sum() or M[:, i].sum()]
lo, hi = min(show_rows), max(show_rows)
Ms = M[lo:hi + 1, lo:hi + 1]
ax.imshow(np.log1p(Ms), cmap=S.SEQ_BLUE, vmin=0, vmax=np.log1p(Ms.max()))
for i in range(Ms.shape[0]):
    for j in range(Ms.shape[1]):
        if Ms[i, j]:
            dark = np.log1p(Ms[i, j]) > 0.55 * np.log1p(Ms.max())
            ax.text(j, i, int(Ms[i, j]), ha="center", va="center", fontsize=9 if i == j else 8,
                    fontweight="bold" if i == j else None, color="white" if dark else S.INK)
ticks = lbl[lo:hi + 1]
ax.set_xticks(range(len(ticks)), ticks, fontsize=9)
ax.set_yticks(range(len(ticks)), ticks, fontsize=9)
ax.set_xlabel("SAM 3 count", fontsize=11)
ax.set_ylabel("Human count", fontsize=11)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)

# ---- per-class agreement ----
axc = fig.add_subplot(gs[0, 2:4])
classes = S.CLASS_ORDER
cls = np.array([R[s]["object_class"] for s in lab])
acc = np.array([np.mean(sc[cls == c] == hum[cls == c]) for c in classes])
order = np.argsort(acc)
ypos = np.arange(len(classes))
cols = [GOOD if acc[i] >= 0.9 else BAD for i in order]
axc.barh(ypos, acc[order], color=cols, height=0.68)
for y, i in zip(ypos, order):
    axc.text(acc[i] - 0.015, y, f"{acc[i]*100:.0f}%", ha="right", va="center", fontsize=8.5,
             color="white", fontweight="bold")
axc.set_yticks(ypos, [S.pretty(classes[i]) for i in order], fontsize=9.5)
axc.set_xlim(0, 1); axc.set_xticks([])
axc.spines["bottom"].set_visible(False)
axc.tick_params(length=0)
axc.set_title("exact match by class", fontsize=10.5, color=S.INK2, pad=4)

# ---- examples ----
for j, sid in enumerate(show):
    a = fig.add_subplot(gs[1, j])
    r = R[sid]
    n, masks, (H, W) = sam_count(sid, need_masks=True)
    img = np.asarray(Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB"))
    a.imshow(img)
    for q, m in enumerate(masks):
        a.contour(np.arange(0, W, 4) + 2, np.arange(0, H, 4) + 2, m[::4, ::4].astype(float),
                  levels=[0.5], colors=[S.INST[q % 8]], linewidths=1.2)
    a.set_xlim(0, W); a.set_ylim(H, 0)
    a.set_xticks([]); a.set_yticks([])
    ok = n == r["observed_count"]
    for sp in a.spines.values():
        sp.set_visible(True); sp.set_color(GOOD if ok else BAD); sp.set_linewidth(2.2)
    a.set_title(S.pretty(r["object_class"]), fontsize=10, pad=3, color=S.INK)
    a.set_xlabel(f"human {r['observed_count']}  ·  SAM {n}", fontsize=10, labelpad=4,
                 color=GOOD if ok else BAD, fontweight="bold")

os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "slide_sam3_vs_human.png"))
fig.savefig(os.path.join(out, "slide_sam3_vs_human.pdf"))
print(f"exact {exact:.4f} within1 {within1:.4f} n {len(lab)}")
