"""Export the exact CV splits used by probe.py / probe_centers.py for external comparison.

usage: python -I export_splits.py DATA_DIR REVIEWS_JSON OUT_DIR
Writes OUT_DIR/splits/
  folds.csv        one row per labelled image: id, image_path, class, requested, human count,
                   status, test_fold (0-4)
  splits_long.csv  one row per (fold, image): role in {train, val, test}
                   (train+val = our training fold; val = the 1/8 slice we used for early
                   stopping / threshold selection; another model may merge val into train)
  excluded.csv     the 60 'uncertain' images (never in train/val/test)
  README.txt       protocol description
and asserts the folds match those stored in OUT_DIR/probe_predictions.npz.
"""
import csv
import json
import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

data, rev, out = sys.argv[1:4]
ids = json.load(open(os.path.join(data, "ids.json")))
REV = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
keep = [s for s in ids if REV[s]["annotation_status"] != "uncertain"]
excl = [s for s in ids if REV[s]["annotation_status"] == "uncertain"]
N = len(keep)
cls_names = sorted({REV[s]["object_class"] for s in ids})
cls = np.array([cls_names.index(REV[s]["object_class"]) for s in keep])
tgt = np.array([REV[s]["target_count"] for s in keep])
strata = cls * 4 + (tgt - 3)

test_fold = np.zeros(N, int)
role = {}
for fi, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(N), strata)):
    test_fold[te] = fi
    va = np.random.default_rng(fi).choice(tr, size=len(tr) // 8, replace=False)
    for i in tr:
        role[(fi, i)] = "train"
    for i in va:
        role[(fi, i)] = "val"
    for i in te:
        role[(fi, i)] = "test"

saved = np.load(os.path.join(out, "probe_predictions.npz"))
assert list(saved["ids"]) == keep, "image order differs from the saved run"
assert (saved["fold"] == test_fold).all(), "folds differ from the saved run"

d = os.path.join(out, "splits")
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, "folds.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "image_path", "object_class", "requested_count", "human_count", "annotation_status", "test_fold"])
    for i, s in enumerate(keep):
        r = REV[s]
        w.writerow([s, r["image_path"], r["object_class"], r["target_count"], r["observed_count"],
                    r["annotation_status"], test_fold[i]])
with open(os.path.join(d, "splits_long.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["fold", "id", "role"])
    for fi in range(5):
        for i, s in enumerate(keep):
            w.writerow([fi, s, role[(fi, i)]])
with open(os.path.join(d, "excluded.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "image_path", "object_class", "requested_count", "notes"])
    for s in excl:
        r = REV[s]
        w.writerow([s, r["image_path"], r["object_class"], r["target_count"], r["notes"]])

counts = {fi: {k: sum(1 for i in range(N) if role[(fi, i)] == k) for k in ["train", "val", "test"]} for fi in range(5)}
readme = f"""Cross-validation splits for the SD3.5-Medium numeracy dataset (v3, 600 generations).

Population: the {N} images whose annotation_status is 'correct' or 'incorrect'
({sum(REV[s]['annotation_status']=='correct' for s in keep)} correct,
{sum(REV[s]['annotation_status']=='incorrect' for s in keep)} incorrect).
The {len(excl)} images marked 'uncertain' are excluded entirely (excluded.csv).

Folds: 5-fold StratifiedKFold(shuffle=True, random_state=0) from scikit-learn,
stratified on object_class x requested_count (40 strata), applied to the {N} ids in
ascending id order. Every image is in the test set of exactly one fold (folds.csv,
column test_fold). Test folds have {np.bincount(test_fold).tolist()} images.

Within each fold, the remaining images are the training fold. We additionally held out
a validation slice of len(train)//8 images, drawn with numpy.random.default_rng(fold)
.choice(train, size, replace=False), for early stopping and for choosing the peak
threshold (splits_long.csv, role='val'). Per fold: {counts[0]}.
A model being compared may use the val images for training or for its own
model selection; it must never use the fold's test images for anything.

Reported metrics are pooled over the five test folds ({N} out-of-fold predictions),
scored against the human labels: exact count = (predicted count == human_count);
correctness = (predicted count == requested_count) vs annotation_status == 'correct'.
"""
open(os.path.join(d, "README.txt"), "w", encoding="utf-8").write(readme)
print(readme)
print("written to", d)
