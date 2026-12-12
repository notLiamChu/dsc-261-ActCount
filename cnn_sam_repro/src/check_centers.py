"""Shortcut / sanity checks for the center-peak counter.  usage: python -I check_centers.py OUT_DIR"""
import os
import sys

import numpy as np

C = np.load(os.path.join(sys.argv[1], "probe_centers_predictions.npz"))
t, h, c, cor, s, ids = C["target"], C["human"], C["count"].astype(int), C["correct"], C["sam"], list(C["ids"])
print(f"on FAILURES (n={(~cor).sum()}): pred==human {np.mean(c[~cor]==h[~cor]):.3f} | "
      f"pred==requested {np.mean(c[~cor]==t[~cor]):.3f}")
print(f"on SUCCESSES (n={cor.sum()}): pred==human {np.mean(c[cor]==h[cor]):.3f}")
print(f"predicts requested count overall {np.mean(c==t):.3f} (truth {np.mean(h==t):.3f})")
d = s != h
print(f"where SAM disagrees with human (n={d.sum()}): pred==human {np.mean(c[d]==h[d]):.3f}, pred==SAM {np.mean(c[d]==s[d]):.3f}")
for i in ["0229", "0203", "0222", "0215", "0279", "0244", "0070", "0039", "0017"]:
    if i in ids:
        k = ids.index(i)
        print(f"  {i}: requested {t[k]} human {h[k]} predicted {c[k]}")
err = np.where(c != h)[0]
print("errors:", [(ids[k], int(t[k]), int(h[k]), int(c[k])) for k in err[:20]])
