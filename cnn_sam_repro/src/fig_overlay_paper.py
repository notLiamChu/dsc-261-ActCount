"""Full-width figure: final image + SAM 3 instances (top) vs block-20 PCs 1-3 at 20% (bottom).

usage: python -I fig_overlay_paper.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_DIR ID [ID ...]
PCA basis fitted on all 600 samples (visualization only).
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

data, rev, sam, out = sys.argv[1:5]
show = sys.argv[5:]
TAU, MA = 0.5, 0.005
S.apply()
R = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
ids = json.load(open(os.path.join(data, "ids.json")))
X = np.load(os.path.join(data, "block20_020.npy"), mmap_mode="r")
dev = "cuda" if torch.cuda.is_available() else "cpu"
Sm = torch.zeros(1536, 1536, dtype=torch.float64, device=dev); mu = torch.zeros(1536, dtype=torch.float64, device=dev); n = 0
for i in range(0, len(ids), 20):
    x = torch.from_numpy(np.asarray(X[i:i + 20])).to(dev).float().permute(0, 2, 3, 1).reshape(-1, 1536).double()
    Sm += x.T @ x; mu += x.sum(0); n += len(x)
mu /= n
w, V = torch.linalg.eigh(Sm / n - torch.outer(mu, mu))
B = V[:, -3:].flip(1).float(); mu = mu.float()
P3 = np.stack([((torch.from_numpy(np.asarray(X[i])).to(dev).float().reshape(1536, -1).T - mu) @ B)
               .T.reshape(3, 48, 48).cpu().numpy() for i in range(len(ids))])
row = {s: k for k, s in enumerate(ids)}
# Fix the arbitrary eigenvector signs so colors are reproducible: orient PC1 so SAM 3
# foreground cells are high, and PCs 2-3 so their skew is positive.
fgv, bgv = [], []
for s in ids[:200]:
    g = np.load(os.path.join(sam, f"{s}.npz"))["grid48"].astype(np.float32)
    if len(g):
        f = g.max(0) >= 0.5
        fgv.append(P3[row[s], 0][f].mean()); bgv.append(P3[row[s], 0][~f].mean())
if np.mean(fgv) < np.mean(bgv):
    P3[:, 0] *= -1
for c in (1, 2):
    v = P3[:, c].ravel()
    if np.mean((v - v.mean()) ** 3) < 0:
        P3[:, c] *= -1
lo, hi = np.percentile(P3, 1, axis=(0, 2, 3)), np.percentile(P3, 99, axis=(0, 2, 3))

nshow = len(show)
fig, axes = plt.subplots(2, nshow, figsize=(S.TEXT_W, 2 * S.TEXT_W / nshow + 0.15),
                         gridspec_kw=dict(wspace=0.05, hspace=0.05))
for j, sid in enumerate(show):
    r = R[sid]
    d = np.load(os.path.join(sam, f"{sid}.npz"))
    H, W = d["hw"]
    masks = np.unpackbits(d["masks_bits"], axis=1)[:, :H * W].reshape(-1, H, W).astype(bool)
    keep = (d["scores"] >= TAU) & (masks.mean((1, 2)) >= MA)
    masks, boxes, grid = masks[keep], d["boxes"][keep], d["grid48"][keep].astype(np.float32)
    img = np.asarray(Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB"))
    a, b = axes[0, j], axes[1, j]
    a.imshow(img)
    for k, (bx, m) in enumerate(zip(boxes, masks)):
        a.add_patch(Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec="white", lw=1.4))
        a.add_patch(Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec=S.INK, lw=0.4))
        a.contour(np.arange(0, W, 4) + 2, np.arange(0, H, 4) + 2, m[::4, ::4].astype(float),
                  levels=[0.5], colors=[S.INST[k % 8]], linewidths=0.9)
    rgb = np.clip((P3[row[sid]].transpose(1, 2, 0) - lo) / (hi - lo), 0, 1)
    b.imshow(rgb, interpolation="nearest", extent=(0, 48, 48, 0))
    s = 48 / W
    for k, (bx, g) in enumerate(zip(boxes, grid)):
        b.add_patch(Rectangle((bx[0] * s, bx[1] * s), (bx[2] - bx[0]) * s, (bx[3] - bx[1]) * s,
                              fill=False, ec="white", lw=0.9))
        b.contour(np.arange(48) + .5, np.arange(48) + .5, g, levels=[0.5], colors=[S.INST[k % 8]], linewidths=0.8)
    a.set_xlim(0, W); a.set_ylim(H, 0); b.set_xlim(0, 48); b.set_ylim(48, 0)
    ok = r["annotation_status"] == "correct"
    for ax in (a, b):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    a.set_title(S.pretty(r["object_class"]), fontsize=8, fontweight="bold", pad=11)
    a.text(0.5, 1.015, f"{r['target_count']} → {len(boxes)}", transform=a.transAxes, ha="center",
           va="bottom", fontsize=7.5, color=S.BLUE if ok else S.ORANGE, fontweight=None if ok else "bold")
axes[0, 0].set_ylabel("final image\n+ SAM 3", fontsize=7.5)
axes[1, 0].set_ylabel("block-20\nPCs 1–3 at 20%", fontsize=7.5)
S.save(fig, out, "fig_sam3_layout_20pct")
print("ok")
