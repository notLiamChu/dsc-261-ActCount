"""Dataset figures from the human annotations + final images.

usage: python -I fig_labels.py REVIEWS_JSON IMAGES_DIR OUT_DIR
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

rev, img_dir, out = sys.argv[1:4]
S.apply()
R = json.load(open(rev, encoding="utf-8"))


def rate(cls=None, cnt=None):
    xs = [r for r in R if (cls is None or r["object_class"] == cls) and (cnt is None or r["target_count"] == cnt)]
    return sum(r["annotation_status"] == "correct" for r in xs) / len(xs), len(xs)


# ---- success heatmap ----
M = np.array([[rate(c, k)[0] for k in S.COUNTS] for c in S.CLASS_ORDER])
order = np.argsort(-M.mean(1)); M = M[order]
classes = [S.CLASS_ORDER[i] for i in order]
row_mean, col_mean = M.mean(1), np.array([rate(cnt=k)[0] for k in S.COUNTS])
fig = plt.figure(figsize=(S.COL_W, 2.7))
gs = fig.add_gridspec(2, 2, width_ratios=[4, 1.05], height_ratios=[10, 1.15], wspace=0.06, hspace=0.10)
ax = fig.add_subplot(gs[0, 0])
im = ax.imshow(M, cmap=S.SEQ_BLUE, vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]*100:.0f}", ha="center", va="center", fontsize=7,
                color="white" if M[i, j] > 0.55 else S.INK)
ax.set_xticks(range(4), []); ax.tick_params(labelbottom=False)
ax.set_yticks(range(len(classes)), [S.pretty(c) for c in classes]); ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-.5, 4, 1), minor=True); ax.set_yticks(np.arange(-.5, len(classes), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.5); ax.tick_params(which="minor", length=0)
ax.set_title("Generation success (%)", loc="left", pad=4, fontsize=8)
axr = fig.add_subplot(gs[0, 1], sharey=ax)
axr.barh(range(len(classes)), row_mean, color=S.BLUE, height=0.62)
for i, v in enumerate(row_mean):
    axr.text(v + 0.03, i, f"{v*100:.0f}", va="center", fontsize=6.5, color=S.INK2)
axr.set_xlim(0, 1); axr.axis("off"); axr.set_title("class mean", fontsize=7, color=S.INK2, pad=4)
axc = fig.add_subplot(gs[1, 0], sharex=ax)
axc.imshow(col_mean[None], cmap=S.SEQ_BLUE, vmin=0, vmax=1, aspect="auto")
for j, v in enumerate(col_mean):
    axc.text(j, 0, f"{v*100:.0f}", ha="center", va="center", fontsize=7, fontweight="bold",
             color="white" if v > 0.55 else S.INK)
axc.set_yticks([0], ["all classes"]); axc.set_xticks(range(4), [str(k) for k in S.COUNTS])
axc.set_xlabel("Requested count"); axc.tick_params(length=0)
for s in axc.spines.values():
    s.set_visible(False)
axc.set_xticks(np.arange(-.5, 4, 1), minor=True); axc.grid(which="minor", color="white", linewidth=1.5)
axc.tick_params(which="minor", length=0)
cax = fig.add_subplot(gs[1, 1]); cax.axis("off")
cb = fig.colorbar(im, ax=cax, orientation="horizontal", fraction=0.9, aspect=8, ticks=[0, .5, 1], pad=0)
cb.ax.set_xticklabels(["0", "50", "100"]); cb.ax.tick_params(labelsize=6, length=1.5, width=0.4)
cb.outline.set_linewidth(0.4)
S.save(fig, out, "fig_success_heatmap"); plt.close(fig)


# ---- success vs count ----
def wilson(p, n, z=1.96):
    d = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


fig, ax = plt.subplots(figsize=(S.COL_W, 2.1))
for c in S.CLASS_ORDER:
    ax.plot(S.COUNTS, [rate(c, k)[0] for k in S.COUNTS], color=S.GRAY, lw=0.7, alpha=0.6, zorder=1)
ps = np.array([rate(cnt=k)[0] for k in S.COUNTS]); ns = np.array([rate(cnt=k)[1] for k in S.COUNTS])
lo, hi = wilson(ps, ns)
ax.fill_between(S.COUNTS, lo, hi, color=S.BLUE, alpha=0.15, lw=0, zorder=2)
ax.plot(S.COUNTS, ps, color=S.BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=3)
for k, p in zip(S.COUNTS, ps):
    ax.annotate(f"{p*100:.0f}%", (k, p), xytext=(5, 4), textcoords="offset points", fontsize=7)
ax.set_xticks(S.COUNTS); ax.set_xlim(2.8, 6.25); ax.set_ylim(-0.02, 1.04)
ax.set_yticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"]); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_xlabel("Requested count"); ax.set_ylabel("Success rate (%)")
ax.legend(handles=[Line2D([], [], color=S.BLUE, lw=2, marker="o", ms=4, label="All classes (95% CI)"),
                   Line2D([], [], color=S.GRAY, lw=0.8, label="Individual class")],
          loc="lower left", handlelength=1.8)
S.save(fig, out, "fig_success_vs_count"); plt.close(fig)

# ---- observed vs requested ----
bins = ["≤2", "3", "4", "5", "6", "7", "≥8", "?"]


def obin(o):
    return "?" if o is None else "≤2" if o <= 2 else "≥8" if o >= 8 else str(o)


C = Counter((r["target_count"], obin(r["observed_count"])) for r in R)
T = np.array([[C[(k, b)] for b in bins] for k in S.COUNTS], float); P = T / T.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(S.COL_W, 1.85))
for i, k in enumerate(S.COUNTS):
    for j, b in enumerate(bins):
        v = P[i, j]
        if T[i, j] == 0:
            continue
        match = b == str(k)
        col = S.BLUE if match else (S.GRAY if b == "?" else S.ORANGE)
        size = 720 * v
        ax.scatter(j, i, s=size, color=col, alpha=0.9 if match else 0.75, edgecolor="white", lw=0.6, zorder=3)
        if v >= 0.25:
            ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        elif v >= 0.05:
            r_pt = np.sqrt(size / np.pi)
            ax.annotate(f"{v*100:.0f}", (j, i), xytext=(0, -r_pt - 1), textcoords="offset points",
                        ha="center", va="top", fontsize=5.8, color=S.INK2)
    ax.add_patch(Rectangle((bins.index(str(k)) - .5, i - .5), 1, 1, fill=False, ec=S.BLUE, lw=0.6,
                           ls=(0, (2, 1.5)), zorder=1))
ax.set_xticks(range(len(bins)), bins); ax.set_yticks(range(4), [str(k) for k in S.COUNTS])
ax.set_xlim(-0.6, len(bins) - 0.4); ax.set_ylim(3.6, -0.6)
ax.set_xlabel("Observed count (annotated)"); ax.set_ylabel("Requested")
ax.axvline(len(bins) - 1.5, color=S.GRID, lw=0.8); ax.tick_params(length=0)
for s in ["left", "bottom"]:
    ax.spines[s].set_visible(False)
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, color=c, label=l) for c, l in
                   [(S.BLUE, "matches request"), (S.ORANGE, "miscount"), (S.GRAY, "ambiguous")]],
          loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, handletextpad=0.2, columnspacing=1.0)
S.save(fig, out, "fig_observed_vs_requested"); plt.close(fig)

# ---- example grid ----
show_cls, show_cnt = ["dog", "cat", "umbrella", "toy car"], [3, 4, 5, 6]
rng = np.random.default_rng(7)
fig, axes = plt.subplots(len(show_cls), 8, figsize=(S.TEXT_W, S.TEXT_W * len(show_cls) / 8 + 0.35),
                         gridspec_kw=dict(wspace=0.04, hspace=0.06))
for i, c in enumerate(show_cls):
    for j, k in enumerate(show_cnt):
        cell = [r for r in R if r["object_class"] == c and r["target_count"] == k]
        ok = [r for r in cell if r["annotation_status"] == "correct"]
        bad = [r for r in cell if r["annotation_status"] == "incorrect" and r["observed_count"] is not None]
        for m, pool, col in [(0, ok, S.BLUE), (1, bad, S.ORANGE)]:
            a = axes[i, 2 * j + m]; a.set_xticks([]); a.set_yticks([])
            if pool:
                r = pool[rng.integers(len(pool))]
                im = Image.open(os.path.join(img_dir, *r["image_path"].split("/"))).convert("RGB")
                a.imshow(np.asarray(im.resize((256, 256), Image.LANCZOS)))
                a.text(0.04, 0.95, "✓" if m == 0 else str(r["observed_count"]), transform=a.transAxes,
                       ha="left", va="top", fontsize=7, color="white", fontweight="bold",
                       fontfamily="DejaVu Sans" if m == 0 else None,
                       bbox=dict(boxstyle="round,pad=0.18", fc=col, ec="none"))
            else:
                a.imshow(np.full((8, 8, 3), 243, np.uint8))
                a.text(.5, .5, "no failures", ha="center", va="center", fontsize=6.5, color=S.INK2, transform=a.transAxes)
            for s in a.spines.values():
                s.set_visible(True); s.set_color(col); s.set_linewidth(1.2)
        if i == 0:
            x0, x1 = axes[0, 2 * j].get_position().x0, axes[0, 2 * j + 1].get_position().x1
            fig.text((x0 + x1) / 2, axes[0, 0].get_position().y1 + 0.035, f"requested {k}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            for m, t in enumerate(["correct", "incorrect"]):
                p = axes[0, 2 * j + m].get_position()
                fig.text((p.x0 + p.x1) / 2, p.y1 + 0.008, t, ha="center", va="bottom", fontsize=7, color=S.INK2)
    axes[i, 0].set_ylabel(S.pretty(c), fontsize=8, labelpad=3)
S.save(fig, out, "fig_examples_grid"); plt.close(fig)
print("ok")
