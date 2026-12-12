"""Train the center-peak counter once on all 540 labelled images and apply it to the 60
images the annotators marked 'uncertain' (never seen in training or CV).

usage: python -I predict_uncertain.py DATA_DIR REVIEWS_JSON SAM_DIR OUT_DIR
Same recipe as probe_centers.py: PCA-48 of block-20 @20% fitted on the training images,
3 seeds, flip TTA, peak threshold chosen on a 1/8 validation slice of the training images.
Writes uncertain_predictions.npz.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

data, rev, sam, out = sys.argv[1:5]
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
TAU, MIN_AREA, NPC, SEEDS = 0.5, 0.005, 48, [0, 1, 2]
THRS = np.round(np.arange(0.10, 0.71, 0.025), 3)

ids = json.load(open(os.path.join(data, "ids.json")))
REV = {r["id"]: r for r in json.load(open(rev, encoding="utf-8"))}
NA = len(ids)
lab = np.array([REV[s]["annotation_status"] != "uncertain" for s in ids])
cls_names = sorted({REV[s]["object_class"] for s in ids})
cls = np.array([cls_names.index(REV[s]["object_class"]) for s in ids])
tgt = np.array([REV[s]["target_count"] for s in ids])
onehot = np.concatenate([np.eye(10)[cls], np.eye(4)[tgt - 3]], 1).astype(np.float32)

yy, xx = np.mgrid[0:48, 0:48]
heat = np.zeros((NA, 48, 48), np.float32)
fg = np.zeros((NA, 48, 48), np.float32)
sam_cnt = np.zeros(NA, int)
for k, s in enumerate(ids):
    d = np.load(os.path.join(sam, f"{s}.npz"))
    g = d["grid48"].astype(np.float32)
    g = g[(d["scores"] >= TAU) & (g.mean((1, 2)) >= MIN_AREA)]
    sam_cnt[k] = len(g)
    for gi in g:
        w = gi.sum()
        cy, cx = int(round((gi * yy).sum() / w)), int(round((gi * xx).sum() / w))
        sig = float(np.clip(0.15 * np.sqrt(w), 1.0, 2.5))
        heat[k] = np.maximum(heat[k], np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig ** 2)))
        heat[k, cy, cx] = 1.0
    if len(g):
        fg[k] = g.max(0) >= 0.5

Xb = torch.from_numpy(np.load(os.path.join(data, "block20_020.npy"))).to(dev)   # 600,1536,48,48 fp16
train_idx = np.where(lab)[0]
unc_idx = np.where(~lab)[0]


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
    P = torch.empty(NA, NPC, 48, 48, device=dev)
    for i in range(0, NA, 32):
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
            s.head.bias[0] = -2.19

    def forward(s, x, cond):
        c = cond[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = s.inp(torch.cat([x, c], 1))
        a = s.e1(h)
        b = s.mid(s.e2(Fnn.max_pool2d(a, 2)))
        u = Fnn.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        o = s.head(s.d1(torch.cat([u, a], 1)))
        return o[:, 0], o[:, 1]


def focal(logit, H):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (H >= 0.999).float()
    return -(pos * (1 - p) ** 2 * torch.log(p) + (1 - pos) * (1 - H) ** 4 * p ** 2 * torch.log(1 - p)).sum() \
        / pos.sum().clamp(min=1)


def peaks(hm, thr):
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


rng = np.random.default_rng(123)
va = rng.choice(train_idx, size=len(train_idx) // 8, replace=False)
tr_in = np.setdiff1d(train_idx, va)
mu, V, w = fit_pca(train_idx)
P = project(mu, V, w)
fgm = FG_all[train_idx] > 0.5
if P[train_idx, 0][fgm].mean() < P[train_idx, 0][~fgm].mean():
    P[:, 0] *= -1
hv, hu = [], []
for sd in SEEDS:
    net = train(P, tr_in, va, seed=1000 + sd)
    hv.append(heatmaps(net, P, va))
    hu.append(heatmaps(net, P, unc_idx))
hv, hu = torch.stack(hv).mean(0), torch.stack(hu).mean(0)
accs = [(peaks(hv, t)[0] == CN_all[va]).float().mean().item() for t in THRS]
thr = float(THRS[int(np.argmax(accs))])
cnt, pk = peaks(hu, thr)
cnt = cnt.cpu().numpy()
print(f"threshold {thr:.3f}; validation exact vs SAM {max(accs):.3f}")
print("uncertain images: model vs SAM 3 agree on", f"{np.mean(cnt == sam_cnt[unc_idx]):.3f}",
      "| model == requested", f"{np.mean(cnt == tgt[unc_idx]):.3f}",
      "| SAM == requested", f"{np.mean(sam_cnt[unc_idx] == tgt[unc_idx]):.3f}")
for k, i in enumerate(unc_idx):
    r = REV[ids[i]]
    print(f"  {ids[i]} {r['object_class']:9s} requested {r['target_count']} SAM {sam_cnt[i]} model {cnt[k]}  "
          f"note: {r['notes']!r}")
np.savez_compressed(os.path.join(out, "uncertain_predictions.npz"), ids=np.array([ids[i] for i in unc_idx]),
                    count=cnt, heat_pred=hu.cpu().numpy(), peaks=pk.cpu().numpy(), sam=sam_cnt[unc_idx],
                    target=tgt[unc_idx], threshold=thr)
