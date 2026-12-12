"""Model predictions on images the annotators marked 'uncertain'.

usage: python -I fig_uncertain.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_DIR ID x6
Per example: final image + SAM 3 | block-20 PCs 1-3 @20% | predicted peaks, with the
annotator's note, SAM 3's count and the model's count.
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

data, rev, sam, out = sys.argv[1:5]
show = sys.argv[5:]
TAU, MA = 0.5, 0.005
S.apply()
R = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
U = np.load(os.path.join(out, "uncertain_predictions.npz"))
urow = {s: k for k, s in enumerate(U["ids"])}

ids = json.load(open(os.path.join(data, "ids.json")))
X = np.load(os.path.join(data, "block20_020.npy"), mmap_mode="r")
dev = "cuda" if torch.cuda.is_available() else "cpu"
Sm = torch.zeros(1536, 1536, dtype=torch.float64, device=dev)
mu = torch.zeros(1536, dtype=torch.float64, device=dev)
n = 0
for i in range(0, len(ids), 20):
    x = torch.tensor(np.asarray(X[i:i + 20]), device=dev).float().permute(0, 2, 3, 1).reshape(-1, 1536).double()
    Sm += x.T @ x; mu += x.sum(0); n += len(x)
mu /= n
w, V = torch.linalg.eigh(Sm / n - torch.outer(mu, mu))
B3 = V[:, -3:].flip(1).float(); mu = mu.float()
arow = {s: k for k, s in enumerate(ids)}


def pcs(sid):
    x = torch.tensor(np.asarray(X[arow[sid]]), device=dev).float().reshape(1536, -1).T - mu
    return (x @ B3).T.reshape(3, 48, 48).cpu().numpy()


sub_ids = ids[::5]
allp = np.stack([pcs(s) for s in sub_ids])
sign = np.ones(3)
fgv, bgv = [], []
for s, p in zip(sub_ids, allp):
    g = np.load(os.path.join(sam, f"{s}.npz"))["grid48"].astype(np.float32)
    if len(g):
        f = g.max(0) >= 0.5
        fgv.append(p[0][f].mean()); bgv.append(p[0][~f].mean())
if np.mean(fgv) < np.mean(bgv):
    sign[0] = -1
for c in (1, 2):
    v = allp[:, c].ravel()
    if np.mean((v - v.mean()) ** 3) < 0:
        sign[c] = -1
allp *= sign[None, :, None, None]
lo, hi = np.percentile(allp, 1, axis=(0, 2, 3)), np.percentile(allp, 99, axis=(0, 2, 3))

ncols_ex = 2
nrow = int(np.ceil(len(show) / ncols_ex))
cell = S.TEXT_W / (3 * ncols_ex + 0.3)
fig = plt.figure(figsize=(S.TEXT_W, nrow * (cell + 0.36) + 0.1))
gs = fig.add_gridspec(nrow, ncols_ex, wspace=0.06, hspace=0.42)
for e, sid in enumerate(show):
    r = R[sid]
    k = urow[sid]
    sub = gs[e // ncols_ex, e % ncols_ex].subgridspec(1, 3, wspace=0.05)
    axs = [fig.add_subplot(sub[0, j]) for j in range(3)]
    d = np.load(os.path.join(sam, f"{sid}.npz"))
    H, W = d["hw"]
    g = d["grid48"].astype(np.float32)
    ok = (d["scores"] >= TAU) & (g.mean((1, 2)) >= MA)
    masks = np.unpackbits(d["masks_bits"][ok], axis=1)[:, :H * W].reshape(-1, H, W).astype(bool)
    img = np.asarray(Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB"))
    axs[0].imshow(img)
    for q, m in enumerate(masks):
        axs[0].contour(np.arange(0, W, 4) + 2, np.arange(0, H, 4) + 2, m[::4, ::4].astype(float),
                       levels=[0.5], colors=[S.INST[q % 8]], linewidths=0.7)
    axs[0].set_xlim(0, W); axs[0].set_ylim(H, 0)
    p = pcs(sid) * sign[:, None, None]
    axs[1].imshow(np.clip((p.transpose(1, 2, 0) - lo) / (hi - lo), 0, 1), interpolation="nearest")
    hm = U["heat_pred"][k]
    py, px = np.where(U["peaks"][k])
    axs[2].imshow(hm, cmap="magma", vmin=0, vmax=max(0.3, hm.max()), interpolation="bilinear")
    axs[2].scatter(px, py, s=30, facecolors="none", edgecolors="#4fd1ff", linewidths=0.9, zorder=5)
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    for a in axs[1:]:
        a.set_xlim(-0.5, 47.5); a.set_ylim(47.5, -0.5)
    if e < ncols_ex:
        for a, t in zip(axs, ["final + SAM 3", "input @ 20%", "predicted peaks"]):
            a.set_title(t, fontsize=7, pad=3, color=S.INK2)
    note = r["notes"].strip() or "(no note)"
    x0 = axs[0].get_position().x0
    y0 = axs[0].get_position().y0
    fig.text(x0, y0 - 0.008, f"{S.pretty(r['object_class'])}, requested {r['target_count']}   "
             f"SAM 3: {int(U['sam'][k])}   model @ 20%: {int(U['count'][k])}",
             fontsize=7, va="top", color=S.INK)
    fig.text(x0, y0 - 0.008 - 0.11 / nrow, f"annotator: “{note}”", fontsize=6.5, va="top",
             color=S.INK2, style="italic")
S.save(fig, out, "fig_uncertain_examples")
print("ok")
