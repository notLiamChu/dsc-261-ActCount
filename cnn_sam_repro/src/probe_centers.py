"""Center-peak counting from the 20% state (CenterNet-style), same protocol as probe.py.

usage: python -I probe_centers.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_DIR

Same 540 images, same 5 folds (StratifiedKFold seed 0 over class x requested count),
same per-fold PCA-48 of block-20 @20%, same inputs (PCA maps + class/count one-hot),
same 3-seed ensemble + horizontal-flip TTA as the density model in probe.py.
Only the head changes:
  target  = max over SAM 3 instances of a Gaussian centerd on the instance's mask
            centroid (rounded to a cell; peak value 1; sigma grows with object size)
  loss    = CenterNet penalty-reduced focal loss + 0.5 * foreground BCE
  count   = number of 3x3 local maxima of the predicted heatmap above a threshold that
            is chosen on a held-out slice of the TRAINING fold
Writes probe_centers_results.json and probe_centers_predictions.npz.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

data, rev, sam, out = sys.argv[1:5]
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
TAU, MIN_AREA, NPC, SEEDS = 0.5, 0.005, 48, [0, 1, 2]
THRS = np.round(np.arange(0.10, 0.71, 0.025), 3)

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

# ---------------- SAM 3 -> center heatmaps ----------------
yy, xx = np.mgrid[0:48, 0:48]
heat = np.zeros((N, 48, 48), np.float32)
fg = np.zeros((N, 48, 48), np.float32)
sam_cnt = np.zeros(N, int)
centers = []
for k, s in enumerate(ids_k):
    d = np.load(os.path.join(sam, f"{s}.npz"))
    g = d["grid48"].astype(np.float32)
    ok = (d["scores"] >= TAU) & (g.mean((1, 2)) >= MIN_AREA)
    g = g[ok]
    sam_cnt[k] = len(g)
    cs = []
    for gi in g:
        w = gi.sum()
        cy, cx = int(round((gi * yy).sum() / w)), int(round((gi * xx).sum() / w))
        sig = float(np.clip(0.15 * np.sqrt(w), 1.0, 2.5))
        heat[k] = np.maximum(heat[k], np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig ** 2)))
        heat[k, cy, cx] = 1.0
        cs.append((cy, cx, sig))
    centers.append(cs)
    if len(g):
        fg[k] = g.max(0) >= 0.5
n_pos = np.array([(h == 1).sum() for h in heat])
print(f"N={N}; center cells per image == SAM count: {np.mean(n_pos == sam_cnt):.3f} "
      f"(collisions merge centers)", flush=True)

# Optional 5th arg: input key, e.g. block20_030 or latent_040 (read from DATA_DIR/feat/<key>.npy).
# Default reproduces the original run (block20_020 from DATA_DIR/block20_020.npy, unsuffixed outputs).
FEATURE = sys.argv[5] if len(sys.argv) > 5 else "block20_020"
SUFFIX = f"_{FEATURE}" if len(sys.argv) > 5 else ""
IS_LATENT = FEATURE.startswith("latent")
fpath = os.path.join(data, "feat", f"{FEATURE}.npy")
if not os.path.exists(fpath):
    fpath = os.path.join(data, f"{FEATURE}.npy")
Xb = np.load(fpath, mmap_mode="r")
Xb = torch.from_numpy(np.ascontiguousarray(Xb[keep])).to(dev)
if IS_LATENT:                                       # (N,16,128,128) -> (N,16,48,48)
    Xb = Fnn.adaptive_avg_pool2d(Xb.float(), 48)
print(f"input {FEATURE} from {fpath}: {tuple(Xb.shape)}", flush=True)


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
    w, V = torch.linalg.eigh(S / n - torch.outer(mu, mu))
    return mu.float(), V.flip(1)[:, :NPC].float(), w.flip(0)[:NPC].float()


def project(mu, V, w):
    P = torch.empty(N, NPC, 48, 48, device=dev)
    for i in range(0, N, 32):
        x = Xb[i:i + 32].float().permute(0, 2, 3, 1) - mu
        P[i:i + 32] = ((x @ V) / w.sqrt()).permute(0, 3, 1, 2)
    return P


class Block(nn.Module):
    def __init__(s, a, b, p):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(),
                            nn.Dropout2d(p), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())

    def forward(s, x):
        return s.f(x)


class CenterNet(nn.Module):
    def __init__(s, cin, w=64, p=0.1):
        super().__init__()
        s.inp = nn.Conv2d(cin + 14, w, 1)
        s.e1 = Block(w, w, p)
        s.e2 = Block(w, 2 * w, p)
        s.mid = Block(2 * w, 2 * w, p)
        s.d1 = Block(3 * w, w, p)
        s.head = nn.Conv2d(w, 2, 1)
        nn.init.constant_(s.head.bias, 0.0)
        with torch.no_grad():
            s.head.bias[0] = -2.19                         # CenterNet prior

    def forward(s, x, cond):
        c = cond[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = s.inp(torch.cat([x, c], 1))
        a = s.e1(h)
        b = s.mid(s.e2(Fnn.max_pool2d(a, 2)))
        u = Fnn.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        o = s.head(s.d1(torch.cat([u, a], 1)))
        return o[:, 0], o[:, 1]                             # heat logit, fg logit


def focal(logit, H):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (H >= 0.999).float()
    lp = pos * (1 - p) ** 2 * torch.log(p)
    ln = (1 - pos) * (1 - H) ** 4 * p ** 2 * torch.log(1 - p)
    return -(lp + ln).sum() / pos.sum().clamp(min=1)


def peaks(hm, thr):
    """hm: (n,48,48) tensor of probabilities -> counts (n,) and peak masks."""
    mx = Fnn.max_pool2d(hm[:, None], 3, 1, 1)[:, 0]
    pk = (hm == mx) & (hm >= thr)
    return pk.sum((1, 2)), pk


C_all = torch.from_numpy(onehot).to(dev)
H_all = torch.from_numpy(heat).to(dev)
FG_all = torch.from_numpy(fg).to(dev)
CN_all = torch.from_numpy(sam_cnt).to(dev)


def heatmaps(net, X, idx):
    net.eval()
    with torch.no_grad():
        a, _ = net(X[idx], C_all[idx])
        b, _ = net(X[idx].flip(3), C_all[idx])
        return (torch.sigmoid(a) + torch.sigmoid(b).flip(2)) / 2


def train(X, tr, va, seed, epochs=300, patience=40):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = CenterNet(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state, bad = -1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = tr[np.random.permutation(len(tr))]
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            x, h, f = X[b], H_all[b], FG_all[b]
            flip = torch.rand(len(b), device=dev) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            h = torch.where(flip[:, None, None], h.flip(2), h)
            f = torch.where(flip[:, None, None], f.flip(2), f)
            x = x + 0.05 * torch.randn_like(x)
            ph, pf = net(x, C_all[b])
            loss = focal(ph, h) + 0.5 * Fnn.binary_cross_entropy_with_logits(pf, f)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        hm = heatmaps(net, X, va)
        v = max((peaks(hm, t)[0] == CN_all[va]).float().mean().item() for t in (0.2, 0.3, 0.4))
        if v > best + 1e-4:
            best, bad = v, 0
            state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad > patience:
                break
    net.load_state_dict(state)
    return net


strata = cls * 4 + (tgt - 3)
skf = StratifiedKFold(5, shuffle=True, random_state=0)
count = np.zeros(N)
hm_out = np.zeros((N, 48, 48), np.float32)
pk_out = np.zeros((N, 48, 48), bool)
fold_of = np.zeros(N, int)
thr_of = np.zeros(5)
for fi, (tr, te) in enumerate(skf.split(np.zeros(N), strata)):
    t0 = time.time()
    fold_of[te] = fi
    rng = np.random.default_rng(fi)
    va = rng.choice(tr, size=len(tr) // 8, replace=False)      # same split as probe.py
    tr_in = np.setdiff1d(tr, va)
    if IS_LATENT:      # no PCA: per-channel standardisation with training-fold statistics
        m_, s_ = Xb[tr].mean((0, 2, 3), keepdim=True), Xb[tr].std((0, 2, 3), keepdim=True)
        P = (Xb - m_) / s_
    else:
        mu, V, w = fit_pca(tr)
        P = project(mu, V, w)
        pc1 = P[:, 0]
        fgm = FG_all[tr] > 0.5
        if pc1[tr][fgm].mean() < pc1[tr][~fgm].mean():
            P[:, 0] *= -1
    hv, ht = [], []
    for sd in SEEDS:
        net = train(P, tr_in, va, seed=100 * fi + sd)
        hv.append(heatmaps(net, P, va))
        ht.append(heatmaps(net, P, te))
    hv, ht = torch.stack(hv).mean(0), torch.stack(ht).mean(0)
    accs = [(peaks(hv, t)[0] == CN_all[va]).float().mean().item() for t in THRS]
    thr = float(THRS[int(np.argmax(accs))])
    thr_of[fi] = thr
    c, pk = peaks(ht, thr)
    count[te] = c.cpu().numpy()
    hm_out[te] = ht.cpu().numpy()
    pk_out[te] = pk.cpu().numpy()
    print(f"fold {fi}: {time.time()-t0:.0f}s thr={thr:.3f}  count exact vs human "
          f"{np.mean(count[te] == human[te]):.3f}", flush=True)
    del P
    torch.cuda.empty_cache()

rng = np.random.default_rng(0)
B = [rng.integers(0, N, N) for _ in range(2000)]
r = count.astype(int)
ch = r == tgt


def ci(f):
    v = [f(i) for i in B]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# continuous score for AUC: soft count = sum over peaks of peak height, compared to request
soft = np.array([np.clip(hm_out[i][(hm_out[i] == np.maximum.reduce([np.roll(np.roll(hm_out[i], dy, 0), dx, 1)
                                                                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)]))
                                    & (hm_out[i] >= 0.05)], 0, None).sum() for i in range(N)])
score = -np.abs(r - tgt) - 0.1 * np.abs(soft - tgt)
res = {
    "n": int(N), "thresholds_by_fold": thr_of.tolist(),
    "count_exact_vs_human": float(np.mean(r == human)),
    "count_exact_vs_human_ci95": ci(lambda i: np.mean(r[i] == human[i])),
    "count_within1_vs_human": float(np.mean(np.abs(r - human) <= 1)),
    "count_mae_vs_human": float(np.mean(np.abs(r - human))),
    "count_bias_vs_human": float(np.mean(r - human)),
    "count_exact_vs_sam": float(np.mean(r == sam_cnt)),
    "correctness_acc": float(np.mean(ch == correct)),
    "correctness_acc_ci95": ci(lambda i: np.mean(ch[i] == correct[i])),
    "correctness_auc": float(roc_auc_score(correct, score)),
    "correctness_auc_ci95": ci(lambda i: roc_auc_score(correct[i], score[i])),
    "fail_recall": float(np.mean(~ch[~correct])),
    "fail_precision": float(np.mean(~correct[~ch])),
    "by_target": {int(k): {"count_exact": float(np.mean(r[tgt == k] == human[tgt == k])),
                           "count_exact_ci95": ci(lambda i, k=k: np.mean((r[i] == human[i])[tgt[i] == k])),
                           "correctness_acc": float(np.mean(ch[tgt == k] == correct[tgt == k])),
                           "n": int((tgt == k).sum())} for k in [3, 4, 5, 6]},
}
conf = np.zeros((10, 10), int)
for a, b in zip(np.clip(human, 0, 9), np.clip(r, 0, 9)):
    conf[a, b] += 1
res["confusion_human_rows_pred_cols_0to9"] = conf.tolist()
res["feature"] = FEATURE
json.dump(res, open(os.path.join(out, f"probe_centers_results{SUFFIX}.json"), "w"), indent=1)
np.savez_compressed(os.path.join(out, f"probe_centers_predictions{SUFFIX}.npz"), ids=np.array(ids_k), fold=fold_of,
                    count=count, score=score, soft=soft, heat_pred=hm_out, peaks=pk_out, heat_target=heat,
                    target=tgt, human=human, sam=sam_cnt, correct=correct, cls=cls)
print(json.dumps({k: v for k, v in res.items() if k != "confusion_human_rows_pred_cols_0to9"}, indent=1))
