"""Compare the center-peak counter with Molmo2-4B on fold 0 (same 108 test images).

usage: python -I compare_molmo.py OUT_DIR MOLMO_CSV
Writes
  fig_molmo_timecourse   single column: exact count + correctness accuracy vs progress
  fig_molmo_confusion    single column: count confusion at 20%, ours vs Molmo
  fig_molmo_by_class     single column: exact count by class at 20%
  molmo_comparison.json  numbers (paired bootstrap / McNemar on identical images)
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

out, mcsv = sys.argv[1:3]
S.apply()
PCT = ["000", "010", "020", "030", "040", "050"]
CLASSES = ["apple", "backpack", "book", "bottle", "cat", "chair", "cup", "dog", "toy car", "umbrella"]
MOLMO = "#1baf7a"     # palette slot 3 (aqua): passes all-pairs CVD check with blue; orange = failure elsewhere

rows = list(csv.DictReader(open(mcsv, encoding="utf-8")))
M = {}
for r in rows:
    t = int(r["timestep_pct"])
    p = r["molmo_predicted_count"].strip()
    M.setdefault(t, {})[r["sample_id"].zfill(4)] = dict(
        pred=int(float(p)) if p not in ("", "nan", "None") else None,
        human=int(r["human_final_count"]), req=int(r["requested_count"]), cls=r["class"])

ours = {p: np.load(os.path.join(out, f"probe_centers_predictions_block20_{p}.npz")) for p in PCT}
ids = list(ours["000"]["ids"])
fold = ours["000"]["fold"]
f0 = [ids[i] for i in np.where(fold == 0)[0]]
info = {"our_fold0_n": len(f0)}
for t in [0, 10, 20, 30, 40, 50]:
    assert set(M[t]) == set(f0), f"Molmo ids at {t}% differ from our fold-0 test set"
info["same_images_as_our_fold0"] = True
order = sorted(f0)
k_of = {s: i for i, s in enumerate(ids)}
idx = np.array([k_of[s] for s in order])
hum = ours["000"]["human"][idx]
req = ours["000"]["target"][idx]
cor = ours["000"]["correct"][idx]
cls = ours["000"]["cls"][idx]
for t in [0, 10, 20, 30, 40, 50]:
    assert all(M[t][s]["human"] == h for s, h in zip(order, hum)), "human counts disagree"
    assert all(M[t][s]["req"] == q for s, q in zip(order, req)), "requested counts disagree"

rng = np.random.default_rng(0)
B = [rng.integers(0, len(order), len(order)) for _ in range(5000)]


def ci(x):
    v = [x[i].mean() for i in B]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def mcnemar(a, b):
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n10, n01, float(p)


res = {"info": info, "by_step": {}}
series = {k: {"exact": [], "exact_ci": [], "corr": [], "corr_ci": []} for k in ["ours", "molmo"]}
for p in PCT:
    t = int(p)
    oc = ours[p]["count"].astype(int)[idx]
    mc = np.array([M[t][s]["pred"] if M[t][s]["pred"] is not None else -1 for s in order])
    unp = int(np.sum(mc == -1))
    ex_o, ex_m = oc == hum, mc == hum
    cr_o, cr_m = (oc == req) == cor, (mc == req) == cor            # unparseable -> wrong for exact,
    cr_m = np.where(mc == -1, False, cr_m)                          # and wrong for correctness
    for k, ex, cr in [("ours", ex_o, cr_o), ("molmo", ex_m, cr_m)]:
        series[k]["exact"].append(ex.mean()); series[k]["exact_ci"].append(ci(ex))
        series[k]["corr"].append(cr.mean()); series[k]["corr_ci"].append(ci(cr))
    d_ex = [ex_o[i].mean() - ex_m[i].mean() for i in B]
    res["by_step"][t] = dict(
        ours_exact=float(ex_o.mean()), molmo_exact=float(ex_m.mean()),
        exact_diff_ci=[float(np.percentile(d_ex, 2.5)), float(np.percentile(d_ex, 97.5))],
        exact_mcnemar_ours_only_molmo_only_p=mcnemar(ex_o, ex_m),
        ours_correctness_acc=float(cr_o.mean()), molmo_correctness_acc=float(cr_m.mean()),
        correctness_mcnemar_ours_only_molmo_only_p=mcnemar(cr_o, cr_m),
        molmo_unparseable=unp,
        ours_within1=float(np.mean(np.abs(oc - hum) <= 1)),
        molmo_within1=float(np.mean(np.where(mc == -1, False, np.abs(mc - hum) <= 1))),
        molmo_mean_pred=float(mc[mc >= 0].mean()) if (mc >= 0).any() else None,
        molmo_bias=float((mc[mc >= 0] - hum[mc >= 0]).mean()) if (mc >= 0).any() else None)
res["fold0_baselines"] = {"assume_generated_eq_requested_exact": float(np.mean(hum == req)),
                          "majority_correctness_acc": float(max(cor.mean(), 1 - cor.mean()))}
json.dump(res, open(os.path.join(out, "molmo_comparison.json"), "w"), indent=1)

# ---------- time course ----------
x = np.array([0, 10, 20, 30, 40, 50])
fig, axs = plt.subplots(2, 1, figsize=(S.COL_W, 3.2), sharex=True, gridspec_kw=dict(hspace=0.12))
sty = {"ours": (S.BLUE, "o", "Center-peak CNN"), "molmo": (MOLMO, "s", "Molmo2-4B")}
for ax, key, lab, base, blab in [
        (axs[0], "exact", "Exact count acc. (%)", res["fold0_baselines"]["assume_generated_eq_requested_exact"],
         "assume generated = requested"),
        (axs[1], "corr", "Correctness acc. (%)", res["fold0_baselines"]["majority_correctness_acc"],
         "always predict majority")]:
    for k in ["molmo", "ours"]:          # Molmo first (left in legend), center-peak second
        col, mk, name = sty[k]
        y = np.array(series[k][key]); c = np.array(series[k][f"{key}_ci"])
        ax.fill_between(x, c[:, 0], c[:, 1], color=col, alpha=0.13, lw=0)
        ax.plot(x, y, color=col, lw=1.6, marker=mk, ms=3.8, mec="white", mew=0.6, label=name)
    ax.axhline(base, color=S.GRAY, lw=0.9, ls=(0, (3, 2)))
    ax.text(50.5, base + 0.012, blab, fontsize=5.5, color=S.INK2, ha="right", va="bottom")
    ax.set_ylim(0, 1.02); ax.set_yticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"])
    ax.set_ylabel(lab, fontsize=7); ax.yaxis.grid(True); ax.set_axisbelow(True)
axs[1].set_xticks(x, [f"{v}" for v in x]); axs[1].set_xlabel("Denoising progress (%)")
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6, columnspacing=1.0,
              handlelength=1.6, borderaxespad=0.2)
S.save(fig, out, "fig_molmo_timecourse")
plt.close(fig)

# ---------- confusion at 20% ----------
t, p = 20, "020"
oc = ours[p]["count"].astype(int)[idx]
mc = np.array([M[t][s]["pred"] if M[t][s]["pred"] is not None else -1 for s in order])
bins = list(range(1, 10))
lbl = ["≤1"] + [str(v) for v in bins[1:-1]] + ["≥9"]
fig, axs = plt.subplots(1, 2, figsize=(S.COL_W, 1.95), sharey=True, gridspec_kw=dict(wspace=0.08))
for a, (name, pr) in zip(axs, [("Molmo2-4B", mc), ("Center-peak CNN", oc)]):
    Mx = np.zeros((len(bins), len(bins)))
    for h, q in zip(np.clip(hum, 1, 9), pr):
        if q >= 0:
            Mx[h - 1, int(np.clip(q, 1, 9)) - 1] += 1
    Mn = Mx / np.maximum(Mx.sum(1, keepdims=True), 1)
    a.imshow(Mn, cmap=S.SEQ_BLUE, vmin=0, vmax=1)
    for i in range(len(bins)):
        for j in range(len(bins)):
            if Mx[i, j]:
                a.text(j, i, int(Mx[i, j]), ha="center", va="center", fontsize=5,
                       color="white" if Mn[i, j] > 0.55 else S.INK)
    a.set_xticks(range(len(bins)), lbl, fontsize=5.5)
    a.set_title(f"{name}\nexact {np.mean(pr == hum)*100:.1f}%", fontsize=7)
    a.set_xlabel("Predicted at 20%", fontsize=7)
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(False)
axs[0].set_yticks(range(len(bins)), lbl, fontsize=5.5)
axs[0].set_ylabel("Generated (human count)", fontsize=7)
S.save(fig, out, "fig_molmo_confusion")
plt.close(fig)

# ---------- by class at 20% ----------
fig, ax = plt.subplots(figsize=(S.COL_W, 1.9))
xs = np.arange(len(CLASSES))
for o, (name, pr, col) in zip([-0.19, 0.19], [("Molmo2-4B", mc, MOLMO), ("Center-peak CNN", oc, S.BLUE)]):
    v = [np.mean(pr[cls == c] == hum[cls == c]) for c in range(10)]
    ax.bar(xs + o, v, width=0.36, color=col, label=name)
ax.set_xticks(xs, [S.pretty(c) for c in CLASSES], rotation=35, ha="right", fontsize=6.5)
ax.set_ylim(0, 1.05); ax.set_yticks([0, .5, 1], ["0", "50", "100"])
ax.set_ylabel("Exact count @ 20% (%)", fontsize=7); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6, borderaxespad=0.2)
ns = [int((cls == c).sum()) for c in range(10)]
for xi, n in zip(xs, ns):
    ax.text(xi, 1.01, f"n={n}", ha="center", va="bottom", fontsize=4.8, color=S.INK2)
S.save(fig, out, "fig_molmo_by_class")
plt.close(fig)

print(json.dumps(res, indent=1))
