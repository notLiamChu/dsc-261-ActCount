"""Predict the finished image's object count (and hence numeracy correctness) from the
state at 20% denoising.

usage: python -I probe.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_DIR

Protocol
  * 540 images with a human count (annotation_status != uncertain); 5-fold CV stratified
    by class x requested count. Everything fitted (PCA basis, thresholds, scalers,
    networks) is fitted on the training fold only.
  * Training targets come from SAM 3 on the final image (score>=0.5, area>=0.5%):
    per-instance coverage maps on the 48x48 grid -> density map (each instance sums to 1)
    and a foreground mask. Evaluation is against the HUMAN labels.
  * correct_hat = (round(predicted count) == requested count);
    ranking score for AUC = -|predicted count - requested count|.

Methods
  prompt_only    logistic regression on class + requested count  (correctness only)
  pc1_blobs      threshold PC1 of block-20 @20%, count connected components (no learning
                 beyond 2 thresholds picked on the training fold)
  logreg_pca     logistic regression on 6x6-pooled PCA-48 + class/count  (correctness only)
  cnn_latent     density CNN on the noisy latent @20%
  cnn_block20    density CNN on PCA-48 of block-20 activations @20%   <- main model
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

data, rev, sam, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
TAU, MIN_AREA, NPC, SEEDS = 0.5, 0.005, 48, [0, 1, 2]

ids = json.load(open(os.path.join(data, "ids.json")))
REV = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
keep = [i for i, s in enumerate(ids) if REV[s]["annotation_status"] != "uncertain"]
ids_k = [ids[i] for i in keep]
N = len(keep)
cls_names = sorted({REV[s]["object_class"] for s in ids})
cls = np.array([cls_names.index(REV[s]["object_class"]) for s in ids_k])
tgt = np.array([REV[s]["target_count"] for s in ids_k])
human = np.array([REV[s]["observed_count"] for s in ids_k])
correct = np.array([REV[s]["annotation_status"] == "correct" for s in ids_k])
onehot = np.concatenate([np.eye(10)[cls], np.eye(4)[tgt - 3]], 1).astype(np.float32)

# ---------------- SAM 3 targets ----------------
dens = np.zeros((N, 48, 48), np.float32)
fg = np.zeros((N, 48, 48), np.float32)
sam_cnt = np.zeros(N, int)
for k, s in enumerate(ids_k):
    d = np.load(os.path.join(sam, f"{s}.npz"))
    H, W = d["hw"]
    g = d["grid48"].astype(np.float32)
    area = g.mean((1, 2))                       # == mask area fraction (48 | 1024? approx)
    ok = (d["scores"] >= TAU) & (area >= MIN_AREA)
    g = g[ok]
    sam_cnt[k] = len(g)
    if len(g):
        dens[k] = (g / g.sum((1, 2), keepdims=True)).sum(0)
        fg[k] = (g.max(0) >= 0.5)
print(f"N={N}  SAM vs human exact={np.mean(sam_cnt == human):.3f}", flush=True)

# ---------------- inputs ----------------
t0 = time.time()
Xb = np.load(os.path.join(data, "block20_020.npy"), mmap_mode="r")
Xb = torch.from_numpy(np.ascontiguousarray(Xb[keep])).to(dev)          # N,1536,48,48 fp16
Xl = np.load(os.path.join(data, "latent_020.npy"), mmap_mode="r")
Xl = torch.from_numpy(np.ascontiguousarray(Xl[keep])).float()
Xl = Fnn.adaptive_avg_pool2d(Xl, 48).to(dev)                           # N,16,48,48
print(f"loaded inputs in {time.time()-t0:.0f}s", flush=True)


def fit_pca(tr):
    S = torch.zeros(1536, 1536, dtype=torch.float64, device=dev)
    mu = torch.zeros(1536, dtype=torch.float64, device=dev)
    n = 0
    for i in range(0, len(tr), 16):
        x = Xb[tr[i:i + 16]].float().permute(0, 2, 3, 1).reshape(-1, 1536).double()
        S += x.T @ x
        mu += x.sum(0)
        n += len(x)
    mu /= n
    C = S / n - torch.outer(mu, mu)
    w, V = torch.linalg.eigh(C)
    w, V = w.flip(0)[:NPC], V.flip(1)[:, :NPC]
    return mu.float(), V.float(), w.float()


def project(mu, V, w):
    P = torch.empty(N, NPC, 48, 48, device=dev)
    for i in range(0, N, 32):
        x = Xb[i:i + 32].float().permute(0, 2, 3, 1) - mu
        P[i:i + 32] = ((x @ V) / w.sqrt()).permute(0, 3, 1, 2)
    return P


# ---------------- density CNN ----------------
class Block(nn.Module):
    def __init__(s, a, b, p):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(),
                            nn.Dropout2d(p), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())

    def forward(s, x):
        return s.f(x)


class DensityNet(nn.Module):
    def __init__(s, cin, w=64, p=0.1):
        super().__init__()
        s.inp = nn.Conv2d(cin + 14, w, 1)
        s.e1 = Block(w, w, p)
        s.e2 = Block(w, 2 * w, p)
        s.mid = Block(2 * w, 2 * w, p)
        s.d1 = Block(3 * w, w, p)
        s.head = nn.Conv2d(w, 2, 1)

    def forward(s, x, cond):
        c = cond[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = s.inp(torch.cat([x, c], 1))
        a = s.e1(h)
        b = s.mid(s.e2(Fnn.max_pool2d(a, 2)))
        u = Fnn.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        h = s.d1(torch.cat([u, a], 1))
        o = s.head(h)
        return Fnn.softplus(o[:, 0]) * 0.01, o[:, 1]        # density (per cell), fg logit


def train_cnn(X, tr, va, seed, epochs=300, patience=40):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = DensityNet(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    D = torch.from_numpy(dens).to(dev)
    FG = torch.from_numpy(fg).to(dev)
    CN = torch.from_numpy(sam_cnt).float().to(dev)
    C = torch.from_numpy(onehot).to(dev)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = tr[np.random.permutation(len(tr))]
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            x, d, f = X[b], D[b], FG[b]
            flip = torch.rand(len(b), device=dev) < 0.5           # horizontal flip aug
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            d = torch.where(flip[:, None, None], d.flip(2), d)
            f = torch.where(flip[:, None, None], f.flip(2), f)
            x = x + 0.05 * torch.randn_like(x)
            pd, pf = net(x, C[b])
            loss = (1e4 * Fnn.mse_loss(pd, d) + Fnn.binary_cross_entropy_with_logits(pf, f)
                    + 0.5 * Fnn.smooth_l1_loss(pd.sum((1, 2)), CN[b]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            pd, _ = net(X[va], C[va])
            v = (pd.sum((1, 2)) - CN[va]).abs().mean().item()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad > patience:
                break
    net.load_state_dict(best_state)
    return net


def predict_cnn(net, X, te):
    C = torch.from_numpy(onehot).to(dev)
    net.eval()
    with torch.no_grad():
        a, fa = net(X[te], C[te])
        b, fb = net(X[te].flip(3), C[te])                      # flip TTA
        d = (a + b.flip(2)) / 2
        f = torch.sigmoid((fa + fb.flip(2)) / 2)
    return d.sum((1, 2)).cpu().numpy(), d.cpu().numpy(), f.cpu().numpy()


# ---------------- PC1 blob counting (no learning but 2 thresholds) ----------------
def blob_count(pc1, thr, min_size):
    lab, n = ndimage.label(pc1 > thr)
    if n == 0:
        return 0
    sizes = ndimage.sum(np.ones_like(pc1), lab, index=np.arange(1, n + 1))
    return int((sizes >= min_size).sum())


# ---------------- CV ----------------
strata = cls * 4 + (tgt - 3)
skf = StratifiedKFold(5, shuffle=True, random_state=0)
pred = {m: np.full(N, np.nan) for m in ["pc1_blobs", "cnn_latent", "cnn_block20"]}
prob = {m: np.full(N, np.nan) for m in ["prompt_only", "logreg_pca"]}
fold_of = np.zeros(N, int)
dens_pred = np.zeros((N, 48, 48), np.float32)
fg_pred = np.zeros((N, 48, 48), np.float32)
for fi, (tr, te) in enumerate(skf.split(np.zeros(N), strata)):
    fold_of[te] = fi
    t0 = time.time()
    rng = np.random.default_rng(fi)
    va = rng.choice(tr, size=len(tr) // 8, replace=False)
    tr_in = np.setdiff1d(tr, va)

    # prompt only
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(onehot[tr], correct[tr])
    prob["prompt_only"][te] = lr.predict_proba(onehot[te])[:, 1]

    # PCA basis on training fold only
    mu, V, w = fit_pca(tr)
    P = project(mu, V, w)                                       # N,48,48,48 (whitened)
    # orient PC1 so that SAM foreground is high on the training fold
    pc1 = P[:, 0].cpu().numpy()
    if np.mean(pc1[tr][fg[tr] > 0.5]) < np.mean(pc1[tr][fg[tr] < 0.5]):
        P[:, 0] *= -1
        pc1 = -pc1

    # PC1 blob counting: grid-search thr/min_size on training fold
    best = (-1, 0, 0)
    for thr in np.quantile(pc1[tr], np.linspace(0.5, 0.9, 17)):
        for ms in [1, 4, 8, 16, 32, 48]:
            acc = np.mean([blob_count(pc1[i], thr, ms) == sam_cnt[i] for i in tr])
            if acc > best[0]:
                best = (acc, thr, ms)
    pred["pc1_blobs"][te] = [blob_count(pc1[i], best[1], best[2]) for i in te]

    # logistic regression on pooled PCA (+prompt)
    pooled = Fnn.adaptive_avg_pool2d(P, 6).reshape(N, -1).cpu().numpy()
    Z = np.concatenate([pooled, onehot], 1)
    sc = StandardScaler().fit(Z[tr])
    lr = LogisticRegression(C=0.01, max_iter=5000).fit(sc.transform(Z[tr]), correct[tr])
    prob["logreg_pca"][te] = lr.predict_proba(sc.transform(Z[te]))[:, 1]

    # density CNNs (3-seed ensemble)
    for name, X in [("cnn_block20", P), ("cnn_latent", (Xl - Xl[tr].mean((0, 2, 3), keepdim=True))
                                                    / Xl[tr].std((0, 2, 3), keepdim=True))]:
        cs, ds, fs = [], [], []
        for sd in SEEDS:
            net = train_cnn(X, tr_in, va, seed=100 * fi + sd)
            c, d, f = predict_cnn(net, X, te)
            cs.append(c); ds.append(d); fs.append(f)
        pred[name][te] = np.mean(cs, 0)
        if name == "cnn_block20":
            dens_pred[te] = np.mean(ds, 0)
            fg_pred[te] = np.mean(fs, 0)
    del P
    torch.cuda.empty_cache()
    print(f"fold {fi}: {time.time()-t0:.0f}s  pc1(thr q, min)={best[1]:.2f},{best[2]}  "
          + "  ".join(f"{m} exact={np.mean(np.round(pred[m][te]) == human[te]):.3f}"
                      for m in pred), flush=True)


# ---------------- metrics ----------------
def boot_ci(f, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = [f(rng.integers(0, N, N)) for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


res = {"n": int(N), "n_correct": int(correct.sum()), "folds": 5, "seeds": SEEDS,
       "sam_vs_human_exact": float(np.mean(sam_cnt == human)), "methods": {}}
for m, p in pred.items():
    r = np.round(p).astype(int)
    score = -np.abs(p - tgt)
    ch = r == tgt
    res["methods"][m] = {
        "count_exact_vs_human": float(np.mean(r == human)),
        "count_exact_vs_human_ci95": boot_ci(lambda i: np.mean(r[i] == human[i])),
        "count_within1_vs_human": float(np.mean(np.abs(r - human) <= 1)),
        "count_mae_vs_human": float(np.mean(np.abs(p - human))),
        "count_bias_vs_human": float(np.mean(p - human)),
        "count_exact_vs_sam": float(np.mean(r == sam_cnt)),
        "correctness_acc": float(np.mean(ch == correct)),
        "correctness_acc_ci95": boot_ci(lambda i: np.mean(ch[i] == correct[i])),
        "correctness_bal_acc": float((np.mean(ch[correct]) + np.mean(~ch[~correct])) / 2),
        "correctness_auc": float(roc_auc_score(correct, score)),
        "correctness_auc_ci95": boot_ci(lambda i: roc_auc_score(correct[i], score[i])),
        "fail_recall": float(np.mean(~ch[~correct])),
        "fail_precision": float(np.mean(~correct[~ch])) if (~ch).any() else None,
    }
for m, p in prob.items():
    res["methods"][m] = {
        "correctness_acc": float(np.mean((p >= 0.5) == correct)),
        "correctness_acc_ci95": boot_ci(lambda i: np.mean((p[i] >= 0.5) == correct[i])),
        "correctness_auc": float(roc_auc_score(correct, p)),
        "correctness_auc_ci95": boot_ci(lambda i: roc_auc_score(correct[i], p[i])),
    }
res["majority_class_acc"] = float(max(correct.mean(), 1 - correct.mean()))
res["assume_target_count_exact_vs_human"] = float(np.mean(tgt == human))

# per requested-count and per-class breakdown for the main model
r = np.round(pred["cnn_block20"]).astype(int)
res["main_by_target"] = {int(k): {"count_exact": float(np.mean(r[tgt == k] == human[tgt == k])),
                                  "correctness_acc": float(np.mean((r[tgt == k] == k) == correct[tgt == k])),
                                  "n": int((tgt == k).sum())} for k in [3, 4, 5, 6]}
res["main_by_class"] = {cls_names[c]: {"count_exact": float(np.mean(r[cls == c] == human[cls == c])),
                                       "correctness_acc": float(np.mean((r[cls == c] == tgt[cls == c]) == correct[cls == c])),
                                       "n": int((cls == c).sum())} for c in range(10)}
conf = np.zeros((10, 10), int)
for a, b in zip(human, np.clip(r, 0, 9)):
    conf[min(a, 9), b] += 1
res["main_confusion_human_rows_pred_cols_0to9"] = conf.tolist()

json.dump(res, open(os.path.join(out, "probe_results.json"), "w"), indent=1)
np.savez(os.path.join(out, "probe_predictions.npz"), ids=np.array(ids_k), fold=fold_of,
         target=tgt, human=human, sam=sam_cnt, correct=correct, cls=cls,
         **{f"count_{m}": p for m, p in pred.items()}, **{f"prob_{m}": p for m, p in prob.items()},
         dens_pred=dens_pred, fg_pred=fg_pred)

print(f"\nN={N} (correct {correct.sum()}, incorrect {(~correct).sum()}); majority acc "
      f"{res['majority_class_acc']:.3f}; 'generated == requested' exact {res['assume_target_count_exact_vs_human']:.3f}")
for m, v in res["methods"].items():
    s = f"{m:13s} correctness acc {v['correctness_acc']:.3f} AUC {v['correctness_auc']:.3f} " \
        f"[{v['correctness_auc_ci95'][0]:.3f},{v['correctness_auc_ci95'][1]:.3f}]"
    if "count_exact_vs_human" in v:
        s += f" | count exact {v['count_exact_vs_human']:.3f} ±1 {v['count_within1_vs_human']:.3f} " \
             f"MAE {v['count_mae_vs_human']:.2f} bias {v['count_bias_vs_human']:+.2f} | fail recall " \
             f"{v['fail_recall']:.3f} prec {v['fail_precision']:.3f}"
    print(s)
