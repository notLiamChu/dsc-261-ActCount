"""How predictability depends on denoising progress.

usage: python -I fig_timestep.py DATA_DIR REVIEWS_JSON OUT_DIR [ID ...]
Reads OUT_DIR/probe_centers_results_<key>.json / _predictions_<key>.npz for
block20_000..050 and latent_000..050, latent_100. Writes
  fig_timestep_curves    single column: exact count accuracy + correctness ROC AUC vs progress
  fig_timestep_example   full width: per example, block-20 PCs 1-3 and predicted peaks per step
  timestep_summary.json  numbers behind the curves (+ paired bootstrap vs 20%)
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

data, rev, out = sys.argv[1:4]
show = sys.argv[4:]
S.apply()
PCT = ["000", "010", "020", "030", "040", "050"]
R = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
base = np.load(os.path.join(out, "probe_predictions.npz"))
po = base["prob_prompt_only"]


def load(key):
    p = np.load(os.path.join(out, f"probe_centers_predictions_{key}.npz"))
    assert (p["ids"] == base["ids"]).all()
    return p


rng = np.random.default_rng(0)
B = [rng.integers(0, len(po), len(po)) for _ in range(2000)]
summ = {}
series = {}
for fam in ["block20", "latent"]:
    keys = [f"{fam}_{p}" for p in PCT] + (["latent_100"] if fam == "latent" else [])
    rows = []
    for k in keys:
        p = load(k)
        hum, cor, tgt, sc = p["human"], p["correct"], p["target"], p["score"]
        r = p["count"].astype(int)
        ex = r == hum
        ev = [np.mean(ex[i]) for i in B]
        av = [roc_auc_score(cor[i], sc[i]) for i in B]
        d = dict(pct=int(k[-3:]), exact=float(ex.mean()), exact_ci=[float(np.percentile(ev, 2.5)), float(np.percentile(ev, 97.5))],
                 auc=float(roc_auc_score(cor, sc)), auc_ci=[float(np.percentile(av, 2.5)), float(np.percentile(av, 97.5))],
                 within1=float(np.mean(np.abs(r - hum) <= 1)), correctness_acc=float(np.mean((r == tgt) == cor)),
                 exact_by_target={int(t): float(ex[tgt == t].mean()) for t in [3, 4, 5, 6]})
        summ[k] = d
        rows.append(d)
    series[fam] = rows
hum, cor, tgt = base["human"], base["correct"], base["target"]
summ["prompt_only_auc"] = float(roc_auc_score(cor, po))
summ["assume_requested_exact"] = float(np.mean(hum == tgt))
# paired: each block-20 step vs block-20 at 20%
ref = load("block20_020")
for p_ in PCT:
    q = load(f"block20_{p_}")
    dv = [np.mean((q["count"][i] == hum[i])) - np.mean((ref["count"][i] == hum[i])) for i in B]
    summ[f"block20_{p_}"]["exact_minus_20pct_ci"] = [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))]
json.dump(summ, open(os.path.join(out, "timestep_summary.json"), "w"), indent=1)

# ---------------- curves ----------------
XS = {0: 0, 10: 1, 20: 2, 30: 3, 40: 4, 50: 5, 100: 6.4}
fig, axs = plt.subplots(2, 1, figsize=(S.COL_W, 3.3), sharex=True, gridspec_kw=dict(hspace=0.12))
sty = {"block20": (S.BLUE, "o", "Block-20 activations (PCA-48)"),
       "latent": (S.INK2, "s", "Noisy latent")}
for ax, metric, ylab in [(axs[0], "exact", "Exact count acc. (%)"), (axs[1], "auc", "Correctness ROC AUC")]:
    for fam, rows in series.items():
        col, mk, lab = sty[fam]
        main = [d for d in rows if d["pct"] <= 50]
        x = [XS[d["pct"]] for d in main]
        y = np.array([d[metric] for d in main])
        lo = np.array([d[f"{metric}_ci"][0] for d in main]); hi = np.array([d[f"{metric}_ci"][1] for d in main])
        ax.fill_between(x, lo, hi, color=col, alpha=0.13, lw=0)
        ax.plot(x, y, color=col, lw=1.6, marker=mk, ms=3.8, mec="white", mew=0.6, label=lab)
        fin = [d for d in rows if d["pct"] == 100]
        if fin:
            d = fin[0]
            ax.errorbar([XS[100]], [d[metric]], yerr=[[d[metric] - d[f"{metric}_ci"][0]], [d[f"{metric}_ci"][1] - d[metric]]],
                        fmt=mk, ms=3.8, color=col, mfc="white", mew=1.0, elinewidth=0.8)
    if metric == "exact":
        ax.axhline(summ["assume_requested_exact"], color=S.GRAY, lw=0.9, ls=(0, (3, 2)))
        ax.text(5.2, summ["assume_requested_exact"] + 0.012, "assume generated = requested", fontsize=5.5,
                color=S.INK2, va="bottom", ha="right")
        ax.set_ylim(0.15, 1.0); ax.set_yticks([.2, .4, .6, .8, 1.0], ["20", "40", "60", "80", "100"])
    else:
        ax.axhline(summ["prompt_only_auc"], color=S.GRAY, lw=0.9, ls=(0, (3, 2)))
        ax.text(5.2, summ["prompt_only_auc"] + 0.006, "prompt only", fontsize=5.5, color=S.INK2, va="bottom", ha="right")
        ax.set_ylim(0.58, 1.0)
    ax.set_ylabel(ylab, fontsize=7)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.axvline(5.7, color=S.GRID, lw=0.8)
axs[1].set_xticks(list(XS.values()), ["0", "10", "20", "30", "40", "50", "100\n(final)"])
axs[1].set_xlabel("Denoising progress at prediction time (%)")
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6, handlelength=1.6,
              columnspacing=1.0, borderaxespad=0.2)
S.save(fig, out, "fig_timestep_curves")
plt.close(fig)

# ---------------- example strips ----------------
if show:
    ids_all = json.load(open(os.path.join(data, "ids.json")))
    arow = {s: k for k, s in enumerate(ids_all)}
    krow = {s: k for k, s in enumerate(base["ids"])}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    preds = {p_: load(f"block20_{p_}") for p_ in PCT}
    rgb = {s: [] for s in show}
    for p_ in PCT:
        X = np.load(os.path.join(data, "feat", f"block20_{p_}.npy"), mmap_mode="r")
        Sm = torch.zeros(1536, 1536, dtype=torch.float64, device=dev)
        mu = torch.zeros(1536, dtype=torch.float64, device=dev); n = 0
        for i in range(0, len(ids_all), 25):
            x = torch.tensor(np.asarray(X[i:i + 25]), device=dev).float().permute(0, 2, 3, 1).reshape(-1, 1536).double()
            Sm += x.T @ x; mu += x.sum(0); n += len(x)
        mu /= n
        w, V = torch.linalg.eigh(Sm / n - torch.outer(mu, mu))
        Bv = V[:, -3:].flip(1).float(); muf = mu.float()

        def proj(s):
            x = torch.tensor(np.asarray(X[arow[s]]), device=dev).float().reshape(1536, -1).T - muf
            return (x @ Bv).T.reshape(3, 48, 48).cpu().numpy()

        ref_ids = ids_all[::6]
        allp = np.stack([proj(s) for s in ref_ids])
        sign = np.ones(3)
        fgv, bgv = [], []
        for s, pp in zip(ref_ids, allp):
            if s in krow:
                f = preds[p_]["heat_target"][krow[s]] > 0.3
                if f.any():
                    fgv.append(pp[0][f].mean()); bgv.append(pp[0][~f].mean())
        if np.mean(fgv) < np.mean(bgv):
            sign[0] = -1
        for c in (1, 2):
            v = allp[:, c].ravel()
            if np.mean((v - v.mean()) ** 3) < 0:
                sign[c] = -1
        allp *= sign[None, :, None, None]
        lo_, hi_ = np.percentile(allp, 1, axis=(0, 2, 3)), np.percentile(allp, 99, axis=(0, 2, 3))
        for s in show:
            rgb[s].append(np.clip(((proj(s) * sign[:, None, None]).transpose(1, 2, 0) - lo_) / (hi_ - lo_), 0, 1))
        del X
        torch.cuda.empty_cache()

    ncol = len(PCT) + 1
    cell = S.TEXT_W / (ncol + 0.35)
    fig = plt.figure(figsize=(S.TEXT_W, len(show) * (2 * cell + 0.32) + 0.15))
    gs = fig.add_gridspec(len(show), 1, hspace=0.18)
    for e, s in enumerate(show):
        r = R[s]
        sub = gs[e].subgridspec(2, ncol, wspace=0.04, hspace=0.04)
        for j, p_ in enumerate(PCT):
            a = fig.add_subplot(sub[0, j]); b = fig.add_subplot(sub[1, j])
            a.imshow(rgb[s][j], interpolation="nearest")
            k = krow[s]
            hm = preds[p_]["heat_pred"][k]
            py, px = np.where(preds[p_]["peaks"][k])
            b.imshow(hm, cmap="magma", vmin=0, vmax=max(0.3, hm.max()), interpolation="bilinear")
            b.scatter(px, py, s=16, facecolors="none", edgecolors="#4fd1ff", linewidths=0.8)
            c = int(preds[p_]["count"][k])
            ok = c == r["observed_count"]
            b.text(0.04, 0.96, str(c), transform=b.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold",
                   color="white", bbox=dict(boxstyle="round,pad=0.15", fc=S.BLUE if ok else S.ORANGE, ec="none"))
            for ax in (a, b):
                ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-0.5, 47.5); ax.set_ylim(47.5, -0.5)
                for sp in ax.spines.values():
                    sp.set_visible(False)
            if e == 0:
                a.set_title(f"{int(p_)}%", fontsize=7.5, pad=3)
            if j == 0:
                a.set_ylabel("PCs 1–3", fontsize=6.5, labelpad=2)
                b.set_ylabel("peaks", fontsize=6.5, labelpad=2)
        top = sub[0, -1].get_position(fig)
        bot = sub[1, -1].get_position(fig)
        fw_in, fh_in = fig.get_size_inches()
        side_in = top.width * fw_in * 1.25                           # square, slightly larger than a cell
        yc = (top.y1 + bot.y0) / 2
        f = fig.add_axes([top.x0 + top.width / 2 - side_in / fw_in / 2 + 0.01, yc - side_in / fh_in / 2,
                          side_in / fw_in, side_in / fh_in])
        img = Image.open(os.path.join(data, "images", *r["image_path"].split("/"))).convert("RGB")
        f.imshow(np.asarray(img.resize((384, 384), Image.LANCZOS)))
        f.set_xticks([]); f.set_yticks([])
        for sp in f.spines.values():
            sp.set_color(S.BLUE if r["annotation_status"] == "correct" else S.ORANGE); sp.set_linewidth(1.2)
        f.set_title("final image" if e == 0 else "", fontsize=7.5, pad=3)
        f.text(0.5, -0.05, f"{S.pretty(r['object_class'])}\nrequested {r['target_count']}, generated {r['observed_count']}",
               transform=f.transAxes, ha="center", va="top", fontsize=6.5, color=S.INK)
    S.save(fig, out, os.environ.get("FIGNAME", "fig_timestep_example"))
    plt.close(fig)

for fam, rows in series.items():
    print(fam, " ".join(f"{d['pct']}%: exact {d['exact']:.3f} auc {d['auc']:.3f}" for d in rows))
print("prompt-only AUC", round(summ["prompt_only_auc"], 3), "| assume-requested exact", round(summ["assume_requested_exact"], 3))
print("ok")
