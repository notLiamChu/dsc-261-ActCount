"""Slide visuals for the center-peak method: four separate panels + a spaced bottom strip.

usage: python -I fig_slide_centers.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_DIR ID
Writes OUT_DIR/slide_centers/
  panel1_sam3_centers.png   final image + SAM 3 masks + object centers
  panel2_target.png         Gaussian center-heatmap target
  panel3_input20.png        block-20 activations @ 20% (PCs 1-3 as RGB)
  panel4_prediction.png     predicted center heatmap + detected peaks
  strip.png / strip.pdf     all four in one wide strip with arrows (13.33 x 2.9 in)
Panels are transparent PNGs with a caption under the image, sized for slides.
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

data, rev, sam, out, sid = sys.argv[1:6]
TAU, MA = 0.5, 0.005
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                     "font.size": 12, "pdf.fonttype": 42, "savefig.dpi": 300})
d_out = os.path.join(out, "slide_centers")
os.makedirs(d_out, exist_ok=True)
R = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
r = R[sid]
P = np.load(os.path.join(out, "probe_centers_predictions_block20_020.npz"))
k = list(P["ids"]).index(sid)
tgt_hm, pred_hm, pk = P["heat_target"][k], P["heat_pred"][k], P["peaks"][k]
count = int(P["count"][k])

# SAM 3 masks
d = np.load(os.path.join(sam, f"{sid}.npz"))
H, W = d["hw"]
g = d["grid48"].astype(np.float32)
ok = (d["scores"] >= TAU) & (g.mean((1, 2)) >= MA)
masks = np.unpackbits(d["masks_bits"][ok], axis=1)[:, :H * W].reshape(-1, H, W).astype(bool)
img = np.asarray(Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB"))
cy, cx = np.where(tgt_hm >= 0.999)

# PCs 1-3 at 20% (visualisation basis on all images, signs fixed as in the paper figures)
ids = json.load(open(os.path.join(data, "ids.json")))
X = np.load(os.path.join(data, "feat", "block20_020.npy"), mmap_mode="r")
dev = "cuda" if torch.cuda.is_available() else "cpu"
Sm = torch.zeros(1536, 1536, dtype=torch.float64, device=dev)
mu = torch.zeros(1536, dtype=torch.float64, device=dev)
n = 0
for i in range(0, len(ids), 25):
    x = torch.tensor(np.asarray(X[i:i + 25]), device=dev).float().permute(0, 2, 3, 1).reshape(-1, 1536).double()
    Sm += x.T @ x; mu += x.sum(0); n += len(x)
mu /= n
w, V = torch.linalg.eigh(Sm / n - torch.outer(mu, mu))
B3 = V[:, -3:].flip(1).float(); muf = mu.float()
arow = {s: i for i, s in enumerate(ids)}


def pcs(s):
    x = torch.tensor(np.asarray(X[arow[s]]), device=dev).float().reshape(1536, -1).T - muf
    return (x @ B3).T.reshape(3, 48, 48).cpu().numpy()


ref = ids[::6]
allp = np.stack([pcs(s) for s in ref])
sign = np.ones(3)
fgv, bgv = [], []
for s, pp in zip(ref, allp):
    gg = np.load(os.path.join(sam, f"{s}.npz"))["grid48"].astype(np.float32)
    if len(gg):
        f = gg.max(0) >= 0.5
        fgv.append(pp[0][f].mean()); bgv.append(pp[0][~f].mean())
if np.mean(fgv) < np.mean(bgv):
    sign[0] = -1
for c in (1, 2):
    v = allp[:, c].ravel()
    if np.mean((v - v.mean()) ** 3) < 0:
        sign[c] = -1
allp *= sign[None, :, None, None]
lo, hi = np.percentile(allp, 1, axis=(0, 2, 3)), np.percentile(allp, 99, axis=(0, 2, 3))
rgb20 = np.clip(((pcs(sid) * sign[:, None, None]).transpose(1, 2, 0) - lo) / (hi - lo), 0, 1)
py, px = np.where(pk)

CAPS = [("SAM 3 masks → centers", "final image"),
        ("Gaussian center target", "one peak per object"),
        ("Block-20 activations", "at 20% denoising (PCs 1–3)"),
        (f"Predicted centers", f"count = {count} peaks")]


def draw(ax, j):
    if j == 0:
        ax.imshow(img)
        for q, m in enumerate(masks):
            ax.contour(np.arange(0, W, 4) + 2, np.arange(0, H, 4) + 2, m[::4, ::4].astype(float),
                       levels=[0.5], colors=[S.INST[q % 8]], linewidths=1.6)
        ax.scatter((cx + 0.5) * W / 48, (cy + 0.5) * H / 48, s=70, c="white", edgecolors=S.INK, linewidths=1.2, zorder=5)
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
    elif j == 1:
        ax.imshow(tgt_hm, cmap="magma", vmin=0, vmax=1, interpolation="bilinear")
    elif j == 2:
        ax.imshow(rgb20, interpolation="nearest")
    else:
        ax.imshow(pred_hm, cmap="magma", vmin=0, vmax=max(0.3, pred_hm.max()), interpolation="bilinear")
        ax.scatter(px, py, s=150, facecolors="none", edgecolors="#4fd1ff", linewidths=2.0, zorder=5)
    if j:
        ax.set_xlim(-0.5, 47.5); ax.set_ylim(47.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(j == 0); sp.set_color("#d6d5d0"); sp.set_linewidth(1.0)


def caption(ax, j, big=12.5, small=10.5):
    ax.text(0.5, -0.07, CAPS[j][0], transform=ax.transAxes, ha="center", va="top", fontsize=big,
            fontweight="bold", color=S.INK)
    ax.text(0.5, -0.20, CAPS[j][1], transform=ax.transAxes, ha="center", va="top", fontsize=small, color=S.INK2)


# ---- separate panels ----
names = ["panel1_sam3_centers", "panel2_target", "panel3_input20", "panel4_prediction"]
for j, nm in enumerate(names):
    fig = plt.figure(figsize=(2.6, 3.25))
    ax = fig.add_axes([0.04, 0.27, 0.92, 0.92 * 2.6 / 3.25])
    draw(ax, j)
    caption(ax, j)
    fig.savefig(os.path.join(d_out, f"{nm}.png"), transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

# ---- spaced strip ----
FW, FH = 13.33, 2.9
fig = plt.figure(figsize=(FW, FH))
side = 1.95                                   # inches per square panel
gap = (FW - 4 * side) / 5
axes = []
for j in range(4):
    x0 = (gap + j * (side + gap)) / FW
    ax = fig.add_axes([x0, 0.31, side / FW, side / FH])
    draw(ax, j)
    caption(ax, j, big=12, small=10)
    axes.append(ax)
for j in range(3):
    a, b = axes[j].get_position(), axes[j + 1].get_position()
    yc = a.y0 + a.height / 2
    fig.add_artist(FancyArrowPatch((a.x1 + 0.012, yc), (b.x0 - 0.012, yc), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=18, lw=1.8, color=S.INK2))
fig.savefig(os.path.join(d_out, "strip.png"), transparent=True)
fig.savefig(os.path.join(d_out, "strip.pdf"), transparent=True)
plt.close(fig)
# ---- split layout: "Training label" block | "Model" block, side by side ----
from matplotlib.patches import FancyBboxPatch

FW, FH = 13.33, 3.85
SIDE, ARW, CNNW, PAD, GAPB = 1.75, 0.55, 1.0, 0.22, 0.55
left_w = PAD + SIDE + ARW + SIDE + PAD
right_w = PAD + SIDE + 0.42 + CNNW + 0.42 + SIDE + PAD
x_left = (FW - (left_w + GAPB + right_w)) / 2
x_right = x_left + left_w + GAPB
y_panel = 0.78                                   # inches from bottom to panel bottom
blk_y0, blk_h = 0.08, 3.25                       # block background (0.7 in of header room above panels)
fig = plt.figure(figsize=(FW, FH))
BG = "#f4f3f0"


def box(x, y, w, h, **kw):
    fig.add_artist(FancyBboxPatch((x / FW, y / FH), w / FW, h / FH, transform=fig.transFigure,
                                  boxstyle="round,pad=0,rounding_size=0.012", **kw))


def panel(xin, j):
    ax = fig.add_axes([xin / FW, y_panel / FH, SIDE / FW, SIDE / FH])
    draw(ax, j)
    caption(ax, j, big=11.5, small=9.5)
    return ax


def arrow(x0, x1, y):
    fig.add_artist(FancyArrowPatch((x0 / FW, y / FH), (x1 / FW, y / FH), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=16, lw=1.6, color=S.INK2))


box(x_left, blk_y0, left_w, blk_h, fc=BG, ec="none", zorder=-10)
box(x_right, blk_y0, right_w, blk_h, fc=BG, ec="none", zorder=-10)
yhead = blk_y0 + blk_h - 0.12
fig.text((x_left + PAD) / FW, yhead / FH, "Training label", fontsize=13, fontweight="bold", va="top", color=S.INK)
fig.text((x_left + PAD) / FW, (yhead - 0.27) / FH, "from the final image", fontsize=9.5, va="top", color=S.INK2)
fig.text((x_right + PAD) / FW, yhead / FH, "Model", fontsize=13, fontweight="bold", va="top", color=S.INK)
fig.text((x_right + PAD) / FW, (yhead - 0.27) / FH, "sees only the generation at 20%", fontsize=9.5, va="top", color=S.INK2)

ymid = y_panel + SIDE / 2
a1 = panel(x_left + PAD, 0)
a2 = panel(x_left + PAD + SIDE + ARW, 1)
arrow(x_left + PAD + SIDE + 0.08, x_left + PAD + SIDE + ARW - 0.08, ymid)

xr = x_right + PAD
a3 = panel(xr, 2)
xc = xr + SIDE + 0.42
arrow(xr + SIDE + 0.06, xc - 0.06, ymid)
box(xc, ymid - 0.42, CNNW, 0.84, fc="white", ec=S.INK2, lw=1.2)
fig.text((xc + CNNW / 2) / FW, (ymid + 0.12) / FH, "CNN", fontsize=13, fontweight="bold", ha="center", va="center", color=S.INK)
fig.text((xc + CNNW / 2) / FW, (ymid - 0.17) / FH, "+ class,\nrequested count", fontsize=8, ha="center", va="center",
         color=S.INK2, linespacing=1.0)
x4 = xc + CNNW + 0.42
arrow(xc + CNNW + 0.06, x4 - 0.06, ymid)
a4 = panel(x4, 3)

# dashed "trained to match" link from target (panel 2) to prediction (panel 4), drawn over the blocks
p2, p4 = a2.get_position(), a4.get_position()
ytop = (blk_y0 + blk_h + 0.22) / FH
xs = [(p2.x0 + p2.x1) / 2, (p4.x0 + p4.x1) / 2]
fig.add_artist(plt.Line2D([xs[0], xs[0], xs[1], xs[1]], [p2.y1 + 0.01, ytop, ytop, p4.y1 + 0.01],
                          transform=fig.transFigure, color=S.BLUE, lw=1.4, ls=(0, (4, 3))))
fig.text((xs[0] + xs[1]) / 2, ytop + 0.012, "CNN is trained so its output matches the target",
         transform=fig.transFigure, ha="center", va="bottom", fontsize=9.5, color=S.BLUE, style="italic")
fig.savefig(os.path.join(d_out, "strip_split.png"), transparent=True, bbox_inches="tight", pad_inches=0.04)
fig.savefig(os.path.join(d_out, "strip_split.pdf"), transparent=True, bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

print("written to", d_out, "| predicted", count, "human", r["observed_count"], "requested", r["target_count"])
