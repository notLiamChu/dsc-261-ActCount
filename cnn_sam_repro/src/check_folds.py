"""Verify every saved run used identical test folds.  usage: python -I check_folds.py OUT_DIR"""
import glob
import os
import sys

import numpy as np

out = sys.argv[1]
ref = np.load(os.path.join(out, "probe_predictions.npz"))
print("reference: probe_predictions.npz (density model); fold sizes", np.bincount(ref["fold"]).tolist())
for f in sorted(glob.glob(os.path.join(out, "probe_centers_predictions*.npz"))):
    p = np.load(f)
    same_ids = (p["ids"] == ref["ids"]).all()
    same_fold = (p["fold"] == ref["fold"]).all()
    print(f"{os.path.basename(f):45s} ids identical: {same_ids}  folds identical: {same_fold}")
