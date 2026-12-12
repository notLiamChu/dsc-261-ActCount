"""Run probe_centers.py for every stored timestep (block-20 and latent).

usage: python -I sweep_timesteps.py   (run from the project root)
Skips keys whose results file already exists. Logs to out/sweep_timesteps.log.
"""
import os
import subprocess
import sys
import time

KEYS = [f"block20_{p}" for p in ["000", "010", "020", "030", "040", "050"]] + \
       [f"latent_{p}" for p in ["000", "010", "020", "030", "040", "050", "100"]]
REV = os.path.join("data", "sd35-numeracy-v3-share", "sd35-v3-reviews.json")
log = open(os.path.join("out", "sweep_timesteps.log"), "a", encoding="utf-8")
for k in KEYS:
    if os.path.exists(os.path.join("out", f"probe_centers_results_{k}.json")):
        print(f"skip {k}", flush=True)
        continue
    t0 = time.time()
    p = subprocess.run([sys.executable, "-I", os.path.join("src", "probe_centers.py"), "data", REV,
                        os.path.join("data", "sam3"), "out", k], capture_output=True, text=True)
    log.write(f"===== {k}\n{p.stdout}\n{p.stderr}\n")
    log.flush()
    lines = [l for l in p.stdout.splitlines() if l.startswith("fold") or '"count_exact_vs_human"' in l
             or '"correctness_auc"' in l]
    status = "ok" if p.returncode == 0 else f"FAILED rc={p.returncode}: {p.stderr.strip().splitlines()[-1:]}"
    print(f"=== {k} ({time.time()-t0:.0f}s) {status}", flush=True)
    for l in lines:
        print("   ", l.strip(), flush=True)
print("SWEEP DONE", flush=True)
