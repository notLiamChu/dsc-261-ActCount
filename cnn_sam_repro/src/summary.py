"""SAM 3 vs human counts, instance stats, and 20% PC1 alignment (no training).

usage: python -I summary.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_JSON
PC1 here comes from a PCA fitted on all 600 samples (descriptive, not a held-out test).
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

data, rev, sam, out = sys.argv[1:5]
TAU, MA = 0.5, 0.005
ids = json.load(open(os.path.join(data, "ids.json")))
R = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
res = {"n_images": len(ids), "tau": TAU, "min_area": MA}

D = {}
for s in ids:
    d = np.load(os.path.join(sam, f"{s}.npz"))
    g = d["grid48"].astype(np.float32)
    area = g.mean((1, 2))
    ok = (d["scores"] >= TAU) & (area >= MA)
    D[s] = dict(grid=g[ok], area=area[ok], scores=d["scores"][ok], n_raw=int((d["scores"] >= TAU).sum()))
pred = {s: len(D[s]["grid"]) for s in ids}
lab = [s for s in ids if R[s]["observed_count"] is not None]
obs = np.array([R[s]["observed_count"] for s in lab])
p = np.array([pred[s] for s in lab])
tgt = np.array([R[s]["target_count"] for s in lab])
st = np.array([R[s]["annotation_status"] == "correct" for s in lab])
p0 = np.array([D[s]["n_raw"] for s in lab])
res["count_agreement"] = {
    "with_area_filter": dict(exact=float((p == obs).mean()), within1=float((abs(p - obs) <= 1).mean()),
                             mae=float(abs(p - obs).mean()), status_agreement=float(((p == tgt) == st).mean())),
    "no_area_filter": dict(exact=float((p0 == obs).mean()), within1=float((abs(p0 - obs) <= 1).mean())),
    "n": len(lab)}
by = defaultdict(list)
for s, ok in zip(lab, p == obs):
    by[f"class={R[s]['object_class']}"].append(ok)
    by[f"target={R[s]['target_count']}"].append(ok)
res["exact_by"] = {k: {"exact": float(np.mean(v)), "n": len(v)} for k, v in sorted(by.items())}
res["sam_minus_human"] = {int(k): v for k, v in sorted(Counter((p - obs).tolist()).items())}
areas = np.concatenate([D[s]["area"] for s in ids])
res["instances"] = dict(total=int(len(areas)), per_image_mean=float(np.mean(list(pred.values()))),
                        mask_area_pct_median=float(np.median(areas) * 100),
                        cells48_median=float(np.median(areas) * 2304),
                        score_median=float(np.median(np.concatenate([D[s]["scores"] for s in ids]))))

# PC1 alignment at 20% (basis on all samples, pixel-subsampled)
X = np.load(os.path.join(data, "block20_020.npy"), mmap_mode="r")
dev = "cuda" if torch.cuda.is_available() else "cpu"
S = torch.zeros(1536, 1536, dtype=torch.float64, device=dev); mu = torch.zeros(1536, dtype=torch.float64, device=dev); n = 0
for i in range(0, len(ids), 20):
    x = torch.from_numpy(np.asarray(X[i:i + 20])).to(dev).float().permute(0, 2, 3, 1).reshape(-1, 1536).double()
    S += x.T @ x; mu += x.sum(0); n += len(x)
mu /= n
w, V = torch.linalg.eigh(S / n - torch.outer(mu, mu))
v1 = V[:, -1].float()
evr = (w.flip(0) / w.sum()).cpu().numpy()
aucs = []
for i, s in enumerate(ids):
    g = D[s]["grid"]
    if len(g) == 0:
        continue
    fg = (g.max(0) >= 0.5).ravel()
    if fg.all() or not fg.any():
        continue
    x = torch.from_numpy(np.asarray(X[i])).to(dev).float().reshape(1536, -1).T - mu.float()
    aucs.append(roc_auc_score(fg, (x @ v1).cpu().numpy()))
aucs = np.array(aucs)
if aucs.mean() < 0.5:
    aucs = 1 - aucs
res["alignment_20pct"] = dict(n_images=int(len(aucs)), pc1_auc_mean=float(aucs.mean()),
                              pc1_auc_median=float(np.median(aucs)), pc1_auc_p10=float(np.percentile(aucs, 10)),
                              pc1_sign_consistent_frac=float(np.mean(aucs > 0.5)),
                              evr_top3=float(evr[:3].sum()), evr_top48=float(evr[:48].sum()))
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
