"""Plain matplotlib versions of the requested-vs-generated charts (separate figures).

usage: python -I fig_plain_requested.py DATA_DIR REVIEWS_JSON OUT_DIR ID ID ID
Writes OUT_DIR/slide_results/plain_heatmap, plain_success_bars, plain_examples (.png/.pdf)
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

data, rev, out = sys.argv[1:4]
examples = sys.argv[4:7]
plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
R = json.load(open(rev, encoding="utf-8"))
RD = {r["id"]: r for r in R}
d = os.path.join(out, "slide_results")
os.makedirs(d, exist_ok=True)
reqs = [3, 4, 5, 6]
cols = ["≤2", "3", "4", "5", "6", "7", "≥8", "?"]


def colkey(o):
    return "?" if o is None else "≤2" if o <= 2 else "≥8" if o >= 8 else str(o)


C = Counter((r["target_count"], colkey(r["observed_count"])) for r in R)
P = np.array([[C[(k, c)] for c in cols] for k in reqs], float)
P = 100 * P / P.sum(1, keepdims=True)

# 1. heatmap
fig, ax = plt.subplots(figsize=(6, 3.4))
im = ax.imshow(P, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i in range(len(reqs)):
    for j in range(len(cols)):
        ax.text(j, i, f"{P[i, j]:.0f}", ha="center", va="center",
                color="white" if P[i, j] > 50 else "black", fontweight="bold" if cols[j] == str(reqs[i]) else None)
ax.set_xticks(range(len(cols)), cols)
ax.set_yticks(range(len(reqs)), reqs)
ax.set_xlabel("Generated count (human annotation; ? = unverifiable)")
ax.set_ylabel("Requested count")
ax.set_title("Requested vs. generated (% of generations, n = 150 per row)")
fig.colorbar(im, ax=ax, label="% of row")
fig.savefig(os.path.join(d, "plain_heatmap.png")); fig.savefig(os.path.join(d, "plain_heatmap.pdf"))
plt.close(fig)

# 2. success bars
sr = [100 * np.mean([r["annotation_status"] == "correct" for r in R if r["target_count"] == k]) for k in reqs]
fig, ax = plt.subplots(figsize=(4, 3.4))
bars = ax.bar([str(k) for k in reqs], sr)
ax.bar_label(bars, fmt="%.0f%%")
ax.set_ylim(0, 100)
ax.set_xlabel("Requested count")
ax.set_ylabel("Generations with correct count (%)")
ax.set_title("Correct count by requested count")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.savefig(os.path.join(d, "plain_success_bars.png")); fig.savefig(os.path.join(d, "plain_success_bars.pdf"))
plt.close(fig)

# 3. examples
fig, axs = plt.subplots(1, len(examples), figsize=(3 * len(examples), 3.3))
for a, sid in zip(np.atleast_1d(axs), examples):
    r = RD[sid]
    a.imshow(Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB"))
    a.set_title(f"{r['object_class']}: requested {r['target_count']}, generated {r['observed_count']}")
    a.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(d, "plain_examples.png")); fig.savefig(os.path.join(d, "plain_examples.pdf"))
plt.close(fig)
print("ok")
