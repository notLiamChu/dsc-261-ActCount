"""List images whose predicted count settles over time (wrong early, right later).  usage: python -I pick_timestep_examples.py OUT_DIR"""
import os
import sys

import numpy as np

out = sys.argv[1]
P = {p: np.load(os.path.join(out, f"probe_centers_predictions_block20_{p}.npz")) for p in ["000", "010", "020", "030", "040", "050"]}
ids, hum, tgt, cor, cls = P["000"]["ids"], P["000"]["human"], P["000"]["target"], P["000"]["correct"], P["000"]["cls"]
C = np.stack([P[p]["count"].astype(int) for p in P], 1)
ok = C == hum[:, None]
names = ["apple", "backpack", "book", "bottle", "cat", "chair", "cup", "dog", "toy car", "umbrella"]
settles = (~ok[:, 0]) & ok[:, 2:].all(1)
print("wrong at 0%, right from 20% on:", settles.sum(), "| of those failures:", (settles & ~cor).sum())
for i in np.where(settles & ~cor)[0][:25]:
    print(ids[i], names[cls[i]], "req", tgt[i], "gen", hum[i], "pred by step", C[i].tolist())
r = np.load(os.path.join(out, "probe_centers_results_latent_100.json".replace(".json", ".json")), allow_pickle=True) if False else None
