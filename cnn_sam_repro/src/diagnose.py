"""Does the 20% model add information beyond the prompt? Within-stratum diagnostics.

usage: python -I diagnose.py OUT_DIR
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

out = sys.argv[1]
Z = np.load(os.path.join(out, "probe_predictions.npz"))
r = json.load(open(os.path.join(out, "probe_results.json")))
tgt, hum, sam, cor, cls, fold = Z["target"], Z["human"], Z["sam"], Z["correct"], Z["cls"], Z["fold"]
cb, cl = Z["count_cnn_block20"], Z["count_cnn_latent"]
po = Z["prob_prompt_only"]

print("count exact vs SAM (training target):",
      {m: round(r["methods"][m]["count_exact_vs_sam"], 3) for m in ["pc1_blobs", "cnn_latent", "cnn_block20"]})
print("main model by requested count:", json.dumps(r["main_by_target"]))
print("\nconfusion (rows = human count 0..9, cols = predicted 0..9):")
for i, row in enumerate(r["main_confusion_human_rows_pred_cols_0to9"]):
    if sum(row):
        print(f"  {i}: {row}")

# How often does the model just output the requested count?
rb = np.round(cb).astype(int)
print(f"\npredicts exactly the requested count: {np.mean(rb == tgt):.3f} (truth: {np.mean(hum == tgt):.3f})")
print(f"on failures, predicts requested count anyway: {np.mean(rb[~cor] == tgt[~cor]):.3f}")
print(f"on failures, predicted count == human count: {np.mean(rb[~cor] == hum[~cor]):.3f}")
print(f"on successes, predicted count == human count: {np.mean(rb[cor] == hum[cor]):.3f}")

# Within requested-count strata: prompt can only use class there
print("\nAUC within each requested count (correct vs incorrect):")
for k in [3, 4, 5, 6]:
    m = tgt == k
    print(f"  n={k}: cnn_block20 {roc_auc_score(cor[m], -np.abs(cb[m]-k)):.3f}  "
          f"cnn_latent {roc_auc_score(cor[m], -np.abs(cl[m]-k)):.3f}  prompt_only {roc_auc_score(cor[m], po[m]):.3f}")

# Combine prompt prior with the 20% model (stacked, out-of-fold)
s_b = -np.abs(cb - tgt)
s_l = -np.abs(cl - tgt)
X_p = np.log(po / (1 - po))[:, None]
comb = {}
for name, X in [("prompt+block20", np.c_[X_p, s_b, np.abs(cb - tgt) < 0.5]),
                ("prompt+latent", np.c_[X_p, s_l, np.abs(cl - tgt) < 0.5])]:
    p = np.zeros(len(cor))
    for f in range(5):
        tr, te = fold != f, fold == f
        p[te] = LogisticRegression(max_iter=2000).fit(X[tr], cor[tr]).predict_proba(X[te])[:, 1]
    comb[name] = p
rng = np.random.default_rng(0)
B = [rng.integers(0, len(cor), len(cor)) for _ in range(2000)]


def ci(s):
    v = [roc_auc_score(cor[i], s[i]) for i in B]
    return f"{roc_auc_score(cor, s):.3f} [{np.percentile(v, 2.5):.3f},{np.percentile(v, 97.5):.3f}]"


def dci(a, b):
    v = [roc_auc_score(cor[i], a[i]) - roc_auc_score(cor[i], b[i]) for i in B]
    return f"{roc_auc_score(cor, a)-roc_auc_score(cor, b):+.3f} [{np.percentile(v, 2.5):+.3f},{np.percentile(v, 97.5):+.3f}]"


print("\ncorrectness AUC (out-of-fold):")
print("  prompt_only     ", ci(po))
print("  cnn_block20     ", ci(s_b))
print("  prompt+block20  ", ci(comb["prompt+block20"]))
print("  prompt+latent   ", ci(comb["prompt+latent"]))
print("paired AUC differences (95% bootstrap CI):")
print("  block20 - prompt          ", dci(s_b, po))
print("  prompt+block20 - prompt   ", dci(comb["prompt+block20"], po))
print("  prompt+block20 - prompt+latent", dci(comb["prompt+block20"], comb["prompt+latent"]))
print("  block20 - latent          ", dci(s_b, s_l))
