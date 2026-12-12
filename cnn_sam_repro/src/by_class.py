"""Per-class exact-count accuracy for each saved center-peak run.  usage: python -I by_class.py OUT_DIR"""
import glob
import json
import os
import sys

import numpy as np

out = sys.argv[1]
names = sorted(json.load(open(os.path.join(os.path.dirname(out), "data", "ids.json"))) and [])  # placeholder
runs = sorted(glob.glob(os.path.join(out, "probe_centers_predictions_*.npz")))
ref = np.load(os.path.join(out, "probe_predictions.npz"))
cls = ref["cls"]
classes = ["apple", "backpack", "book", "bottle", "cat", "chair", "cup", "dog", "toy car", "umbrella"]
n_by = {c: int((cls == i).sum()) for i, c in enumerate(classes)}
print("n per class:", n_by)
hum = ref["human"]
sam = ref["sam"]
print(f"{'run':16s}" + "".join(f"{c[:8]:>9s}" for c in classes) + f"{'all':>8s}{'no-book':>9s}")
print(f"{'SAM 3 (teacher)':16s}" + "".join(f"{np.mean(sam[cls==i]==hum[cls==i])*100:9.1f}" for i in range(10))
      + f"{np.mean(sam==hum)*100:8.1f}{np.mean((sam==hum)[cls!=2])*100:9.1f}")
for f in runs:
    p = np.load(f)
    k = os.path.basename(f)[len("probe_centers_predictions_"):-4]
    ok = p["count"].astype(int) == p["human"]
    print(f"{k:16s}" + "".join(f"{ok[cls==i].mean()*100:9.1f}" for i in range(10))
          + f"{ok.mean()*100:8.1f}{ok[cls!=2].mean()*100:9.1f}")
