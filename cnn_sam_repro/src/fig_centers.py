"""Figures for the center-peak counter.

usage: python -I fig_centers.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_DIR ID1 ID2 [ID3 ID4]

  fig_centers_method   full width: per example, final image + SAM 3 centers | training
                       target | 20% input (block-20 PCs 1-3) | predicted heatmap + peaks
  fig_count_by_target  single column: exact count accuracy vs requested count
  fig_count_confusion  single column: predicted vs human count, density vs center peaks
  fig_roc              single column: ROC for "will this generation be correct?"
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

data, rev, sam, out = sys.argv[1:5]
show = sys.argv[5:]
TAU, MA = 0.5, 0.005
S.apply()
R = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
C = np.load(os.path.join(out, "probe_centers_predictions.npz"))
D = np.load(os.path.join(out, "probe_predictions.npz"))
cres = json.load(open(os.path.join(out, "probe_centers_results.json")))
dres = json.load(open(os.path.join(out, "probe_results.json")))
assert (C["ids"] == D["ids"]).all() and (C["fold"] == D["fold"]).all()
krow = {s: k for k, s in enumerate(C["ids"])}
tgt, hum, cor = C["target"], C["human"], C["correct"]
PEAK = "#eb6834"

# ---------- PCs 1-3 for the input panel (visualisation basis on all samples) ----------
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


allp = np.stack([pcs(s) for s in ids[::5]])
sign = np.ones(3)
fgv, bgv = [], []
for s in ids[::5]:
    g = np.load(os.path.join(sam, f"{s}.npz"))["grid48"].astype(np.float32)
    if len(g):
        f = g.max(0) >= 0.5
        p = pcs(s)[0]
        fgv.append(p[f].mean()); bgv.append(p[~f].mean())
if np.mean(fgv) < np.mean(bgv):
    sign[0] = -1
for c in (1, 2):
    v = allp[:, c].ravel()
    if np.mean((v - v.mean()) ** 3) < 0:
        sign[c] = -1
allp *= sign[None, :, None, None]
lo, hi = np.percentile(allp, 1, axis=(0, 2, 3)), np.percentile(allp, 99, axis=(0, 2, 3))

# ---------- Figure 1: method ----------
stages = ["final + SAM 3", "center target", "input @ 20%", "predicted peaks"]
ne = len(show)
ncol = 4 * min(ne, 2)
nrow = int(np.ceil(ne / 2))
cell = S.TEXT_W / (ncol + 0.25)
fig = plt.figure(figsize=(S.TEXT_W, nrow * (cell + 0.22) + 0.1))
gs = fig.add_gridspec(nrow, min(ne, 2), wspace=0.06, hspace=0.30)
for e, sid in enumerate(show):
    sub = gs[e // 2, e % 2].subgridspec(1, 4, wspace=0.05)
    k = krow[sid]
    r = R[sid]
    d = np.load(os.path.join(sam, f"{sid}.npz"))
    H, W = d["hw"]
    g = d["grid48"].astype(np.float32)
    ok = (d["scores"] >= TAU) & (g.mean((1, 2)) >= MA)
    masks = np.unpackbits(d["masks_bits"][ok], axis=1)[:, :H * W].reshape(-1, H, W).astype(bool)
    img = np.asarray(Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB"))
    tgt_hm = C["heat_target"][k]
    cy, cx = np.where(tgt_hm >= 0.999)
    pred_hm = C["heat_pred"][k]
    py, px = np.where(C["peaks"][k])
    axs = [fig.add_subplot(sub[0, j]) for j in range(4)]
    # (1) final image + SAM 3 outlines + centers
    axs[0].imshow(img)
    for q, m in enumerate(masks):
        axs[0].contour(np.arange(0, W, 4) + 2, np.arange(0, H, 4) + 2, m[::4, ::4].astype(float),
                       levels=[0.5], colors=[S.INST[q % 8]], linewidths=0.7)
    axs[0].scatter((cx + 0.5) * W / 48, (cy + 0.5) * H / 48, s=9, c="white", edgecolors=S.INK, linewidths=0.5, zorder=5)
    axs[0].set_xlim(0, W); axs[0].set_ylim(H, 0)
    # (2) training target
    axs[1].imshow(tgt_hm, cmap="magma", vmin=0, vmax=1, interpolation="bilinear")
    # (3) input
    p = pcs(sid) * sign[:, None, None]
    axs[2].imshow(np.clip((p.transpose(1, 2, 0) - lo) / (hi - lo), 0, 1), interpolation="nearest")
    # (4) prediction
    axs[3].imshow(pred_hm, cmap="magma", vmin=0, vmax=max(0.3, pred_hm.max()), interpolation="bilinear")
    axs[3].scatter(px, py, s=30, facecolors="none", edgecolors="#4fd1ff", linewidths=0.9, zorder=5)
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    for a in axs[1:]:
        a.set_xlim(-0.5, 47.5); a.set_ylim(47.5, -0.5)
    if e < 2:
        for a, t in zip(axs, stages):
            a.set_title(t, fontsize=7, pad=3, color=S.INK2)
    pc_ = int(C["count"][k])
    ok_ = pc_ == r["observed_count"]
    lab = (f"{S.pretty(r['object_class'])}: requested {r['target_count']}, generated {r['observed_count']}"
           f"  \u2192  predicted at 20%: {pc_}")
    axs[0].text(0, -0.17 if e < 2 else -0.08, "", transform=axs[0].transAxes)
    fig.text(axs[0].get_position().x0, axs[0].get_position().y0 - 0.008, lab, fontsize=7, va="top",
             color=S.INK if ok_ else PEAK, transform=fig.transFigure)
S.save(fig, out, "fig_centers_method")
plt.close(fig)


# ---------- helpers ----------
rng = np.random.default_rng(0)
Bs = [rng.integers(0, len(tgt), len(tgt)) for _ in range(2000)]


def acc_ci(ok, mask):
    v = [np.mean(ok[i][mask[i]]) for i in Bs]
    return np.mean(ok[mask]), np.percentile(v, 2.5), np.percentile(v, 97.5)


methods = [("PC1 blobs (no learning)", np.round(D["count_pc1_blobs"]).astype(int), S.GRAY, "s"),
           ("Density CNN", np.round(D["count_cnn_block20"]).astype(int), "#6da7ec", "o"),
           ("Center peaks", C["count"].astype(int), S.BLUE, "D")]

# ---------- Figure 2: exact count accuracy by requested count ----------
fig, ax = plt.subplots(figsize=(S.COL_W, 2.0))
xs = np.arange(5)
labels = ["3", "4", "5", "6", "all"]
off = np.linspace(-0.2, 0.2, len(methods))
for (name, pr, col, mk), o in zip(methods, off):
    ok = pr == hum
    vals = [acc_ci(ok, tgt == k) for k in [3, 4, 5, 6]] + [acc_ci(ok, np.ones_like(ok, bool))]
    m = np.array([v[0] for v in vals]); l = np.array([v[1] for v in vals]); h = np.array([v[2] for v in vals])
    ax.errorbar(xs + o, m, yerr=[m - l, h - m], fmt=mk, ms=4.2, color=col, mec="white", mew=0.6,
                elinewidth=0.9, capsize=0, label=name, zorder=3)
base = [np.mean(hum[tgt == k] == k) for k in [3, 4, 5, 6]] + [np.mean(hum == tgt)]
ax.scatter(xs, base, marker="_", s=120, color=S.INK2, lw=1.0, zorder=2, label="assume generated = requested")
ax.axvline(3.5, color=S.GRID, lw=0.8)
ax.set_xticks(xs, labels); ax.set_xlabel("Requested count")
ax.set_ylim(0, 1.02); ax.set_yticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"])
ax.set_ylabel("Exact count accuracy (%)"); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6, handletextpad=0.3,
          columnspacing=0.9, borderaxespad=0.2)
S.save(fig, out, "fig_count_by_target")
plt.close(fig)

# ---------- Figure 3: confusion, density vs centers ----------
fig, axs = plt.subplots(1, 2, figsize=(S.COL_W, 1.85), sharey=True, gridspec_kw=dict(wspace=0.08))
rng_ = list(range(2, 10))
for a, (name, pr, col, mk) in zip(axs, methods[1:]):
    M = np.zeros((len(rng_), len(rng_)))
    for h, p in zip(np.clip(hum, 2, 9), np.clip(pr, 2, 9)):
        M[h - 2, p - 2] += 1
    Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
    a.imshow(Mn, cmap=S.SEQ_BLUE, vmin=0, vmax=1, origin="upper")
    for i in range(len(rng_)):
        for j in range(len(rng_)):
            if M[i, j]:
                a.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=5,
                       color="white" if Mn[i, j] > 0.55 else S.INK)
    a.set_xticks(range(len(rng_)), ["\u22642"] + [str(v) for v in rng_[1:-1]] + ["\u22659"], fontsize=6)
    a.set_title(f"{name}\nexact {np.mean(pr == hum)*100:.1f}%", fontsize=7)
    a.set_xlabel("Predicted at 20%", fontsize=7)
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(False)
axs[0].set_yticks(range(len(rng_)), ["\u22642"] + [str(v) for v in rng_[1:-1]] + ["\u22659"], fontsize=6)
axs[0].set_ylabel("Generated (human count)", fontsize=7)
S.save(fig, out, "fig_count_confusion")
plt.close(fig)

# ---------- Figure 4: ROC for correctness ----------
fold = C["fold"]
po = D["prob_prompt_only"]
sc_c = C["score"]
sc_d = -np.abs(D["count_cnn_block20"] - tgt)
curves = [("Prompt only (class + count)", po, S.GRAY, (0, (3, 2))),
          ("Density CNN @ 20%", sc_d, "#6da7ec", "-"),
          ("Center peaks @ 20%", sc_c, S.BLUE, "-")]
fig, ax = plt.subplots(figsize=(S.COL_W, 2.4))
aucs = {}
for name, s, col, ls in curves:
    fpr, tpr, _ = roc_curve(cor, s)
    aucs[name] = roc_auc_score(cor, s)
    ax.plot(fpr, tpr, color=col, lw=1.1 if name.startswith("Prompt") else 1.4, ls=ls,
            label=f"{name}  ({aucs[name]:.3f})")
ax.plot([0, 1], [0, 1], color=S.GRID, lw=0.8)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(loc="lower right", fontsize=6, title="ROC AUC", title_fontsize=6)
S.save(fig, out, "fig_roc")
plt.close(fig)

# paired bootstrap differences
v = [roc_auc_score(cor[i], sc_c[i]) - roc_auc_score(cor[i], po[i]) for i in Bs]
v2 = [roc_auc_score(cor[i], sc_c[i]) - roc_auc_score(cor[i], sc_d[i]) for i in Bs]
print("AUCs:", {k: round(v_, 3) for k, v_ in aucs.items()})
print(f"centers - prompt:        {aucs['Center peaks @ 20%']-aucs['Prompt only (class + count)']:+.3f} "
      f"[{np.percentile(v, 2.5):+.3f},{np.percentile(v, 97.5):+.3f}]")
print(f"centers - density:       {aucs['Center peaks @ 20%']-aucs['Density CNN @ 20%']:+.3f} "
      f"[{np.percentile(v2, 2.5):+.3f},{np.percentile(v2, 97.5):+.3f}]")
print("ok")
