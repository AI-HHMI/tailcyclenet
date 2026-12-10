"""Per-video CONTRASTIVE pixel-ID column (idtracker.ai v6 style), the default `--identity` pixel recipe.

No global segments: positives are two images of one tracklet, negatives are images of two tracklets that
coexist in time (so must be different animals). A ResNet-18 (1 channel) embeds a crop into `DIM`
dimensions; the loss pulls positives within distance 1 and pushes negatives beyond 10. Pair families are
drawn half by size, half by their recent loss. Every `check` batches the embedding of a fixed sample is
k-means'ed into N clusters; training stops when the silhouette score plateaus, keeping the best model.
The column is k-means of every embedded row-frame into N classes (initialised from the longest frame run
where exactly N tracklets coexist), P ~ distance^-7. Rotation is handled as in G4 (`pixid.prep`): circle
mask, 0-360 deg augmentation, `TTA` evenly spaced rotations averaged at embedding time.

Why (33-fish 2D clips, three labelled 32-frame windows, same tracks): G4 on the shipped 44 px box crops
labelled 33-42 of 270-1294 tracklets (uniqueness 0.05-0.14) and its per-frame accuracy against the labels
was 0.76 / 0.64 / 0.76; this column on 64 px box-centred crops of 0.6 body length reached 0.995 / 0.973 /
1.0 and passes C0 on all three. Ported from scratch/detector-embedding/pixid_crowd/cont.py.

Output: a `pixid.train_pixid`-shaped dict (probs (1, S, T, N) float16, tid, info, N, uniq, ...), or
dict(fail=True) when there are fewer than N tracklets of >= 4 frames.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn as nn

from . import pixid

DIM = 8
TTA = 4
FIELD_BL = 0.6
OUT_PX = 64


def _sqdist(A, B):
    """(n, m) squared euclidean distances, without the (n, m, d) intermediate."""
    return np.maximum((A * A).sum(1)[:, None] - 2 * A @ B.T + (B * B).sum(1)[None], 0.0)


def kmeans(X, k, init=None, iters=100, seed=0):
    """Lloyd's k-means of X (n, d) -> (labels (n,), centres (k, d)). `init` (k, d) or k-means++."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float64)
    if init is None:
        c = [X[rng.integers(len(X))]]
        d2 = ((X - c[0]) ** 2).sum(1)
        for _ in range(1, k):
            p = d2 / d2.sum() if d2.sum() > 0 else None
            c.append(X[rng.choice(len(X), p=p)])
            d2 = np.minimum(d2, ((X - c[-1]) ** 2).sum(1))
        C = np.stack(c)
    else:
        C = np.asarray(init, np.float64).copy()
    lab = None
    for _ in range(iters):
        new = _sqdist(X, C).argmin(1)
        if lab is not None and (new == lab).all():
            break
        lab = new
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return lab, C


def silhouette(X, lab, n=3000, seed=0):
    """Mean silhouette of a random sample of `n` points (euclidean)."""
    rng = np.random.default_rng(seed)
    i = rng.permutation(len(X))[:n]
    X, lab = np.asarray(X, np.float64)[i], lab[i]
    D = np.sqrt(_sqdist(X, X))
    ks = np.unique(lab)
    if len(ks) < 2:
        return -1.0
    M = np.stack([D[:, lab == k].sum(1) for k in ks], 1)
    cnt = np.array([(lab == k).sum() for k in ks], float)
    own = np.searchsorted(ks, lab)
    a = M[np.arange(len(X)), own] / np.maximum(cnt[own] - 1, 1)
    M = M / cnt[None]
    M[np.arange(len(X)), own] = np.inf
    b = M.min(1)
    s = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    s[cnt[own] <= 1] = 0
    return float(s.mean())


def _net(dim):
    """ResNet-18 on 1-channel crops -> `dim`-D embedding."""
    import torchvision
    m = torchvision.models.resnet18(num_classes=dim)
    m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    m.fc = nn.Linear(512, dim, bias=False)
    return m


def train_contrastive(c, device='cuda', seed=0, N=0, max_batches=15000, patience=30, dim=DIM, npairs=400,
                      alpha=0.5, ss_stop=0.91, log=print):
    """Crops `c` (`crops.box_crops` output) -> a `pixid.train_pixid`-shaped result dict (module docstring).

    N: identities; 0 = the modal number of ok rows per frame.
    Row-frames are (t, s) pairs: every one with `tid[s, t] >= 0` is a tracklet row-frame."""
    t00 = time.time()
    dev = torch.device(device if (device != 'cuda' or torch.cuda.is_available()) else 'cpu')
    cuda = dev.type == 'cuda'
    rng = np.random.default_rng(seed)
    X, ok, ctr, bl = c['crops'], c['ok'], np.nan_to_num(c['ctr']), float(c['bl'])
    S, T = ok.shape
    N = int(N or np.bincount(ok.sum(0)).argmax())
    tid, info, mind, _sep = pixid.tracklets(ctr, ok, bl)
    frag = [k for k, (s, a, b) in enumerate(info) if b - a + 1 >= 4]
    if N < 2 or len(frag) < N:
        log(f'contrastive: {len(frag)} tracklets of >= 4 frames for N {N}: fail')
        return dict(fail=True)
    nal = np.array([info[k][2] - info[k][1] + 1 for k in frag])
    f0 = np.array([info[k][1] for k in frag])
    fe = np.array([info[k][2] for k in frag])
    co = (f0[:, None] <= fe[None]) & (f0[None] <= fe[:, None])
    np.fill_diagonal(co, False)
    ni, nj = np.nonzero(np.triu(co))
    if not len(ni):
        return dict(fail=True)
    fr_row = np.array([info[k][0] for k in frag])
    log(f'contrastive: S {S} T {T} N {N} tracklets {len(frag)} negative pairs {len(ni)} on {dev}')

    with torch.random.fork_rng(devices=[dev] if cuda else []):
        torch.manual_seed(seed)
        Xg = torch.from_numpy(X).to(dev)
        circ = pixid.circle_mask(X.shape[-1], dev)
        m = _net(dim).to(dev)
        opt = torch.optim.Adam(m.parameters(), 1e-3)

        def fwd(x):
            """Run the net on `x` (bf16 autocast on CUDA), returning float32 embeddings."""
            if cuda:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    return m(x).float()
            return m(x)

        def prep(s, t, aug=False, th0=0.0):
            """Pixel-prep the crops of row-frames (`s`, `t`), optionally augmented."""
            return pixid.prep(Xg[s, t][:, None], circ, aug=aug, th0=th0)

        Ps_neg = (nal[ni] + nal[nj]).astype(np.float64)
        Ps_neg /= Ps_neg.sum()
        Ps_pos = nal / nal.sum()
        ls_neg, ls_pos = np.zeros(len(ni)), np.zeros(len(frag))

        def draw(P_s, ls, n):
            """Draw `n` indices from `P_s` mixed with the per-item losses `ls`."""
            P = alpha * P_s + (1 - alpha) * (ls / ls.sum() if ls.sum() > 0 else P_s)
            return rng.choice(len(P), n, p=P / P.sum())

        def img_of(fi, n):
            """Draw `n` random image indices within fragment `fi`."""
            return f0[fi] + (rng.random(n) * nal[fi]).astype(int)

        allidx = np.argwhere(tid.T >= 0)
        evsub = allidx[rng.permutation(len(allidx))[:min(1000 * N, len(allidx))]]

        def embed(idx):
            """Embed the (t, s) pairs in `idx`, averaged over TTA rotations (eval mode, no grad)."""
            m.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(idx), 4096):
                    t = torch.from_numpy(idx[i:i + 4096, 0]).to(dev)
                    s = torch.from_numpy(idx[i:i + 4096, 1]).to(dev)
                    e = sum(fwd(prep(s, t, th0=2 * np.pi * r / TTA)) for r in range(TTA))
                    out.append((e / TTA).cpu().numpy())
            m.train()
            return np.concatenate(out)

        check = max(100, 5 * N)
        best, best_state, best_b, noimp, hist = -1.0, None, 0, 0, []
        for b in range(max_batches):
            pi, ng = draw(Ps_pos, ls_pos, npairs), draw(Ps_neg, ls_neg, npairs)
            na, nb = ni[ng], nj[ng]
            ss = np.concatenate([fr_row[pi], fr_row[pi], fr_row[na], fr_row[nb]])
            tt = np.concatenate([img_of(pi, npairs), img_of(pi, npairs), img_of(na, npairs), img_of(nb, npairs)])
            e = fwd(prep(torch.from_numpy(ss).to(dev), torch.from_numpy(tt).to(dev), aug=True))
            n = npairs
            lp = torch.relu((e[:n] - e[n:2 * n]).norm(dim=1) - 1) ** 2
            lneg = torch.relu(10 - (e[2 * n:3 * n] - e[3 * n:]).norm(dim=1)) ** 2
            loss = torch.cat([lp, lneg]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ls_pos *= 0.98
            ls_neg *= 0.98
            np.add.at(ls_pos, pi, (lp > 0).cpu().numpy())
            np.add.at(ls_neg, ng, (lneg > 0).cpu().numpy())
            if (b + 1) % check == 0:
                E = embed(evsub)
                sc = silhouette(E, kmeans(E, N, iters=30, seed=0)[0])
                hist.append((b + 1, sc, float(loss)))
                log(f'contrastive: batch {b + 1} silhouette {sc:.4f} loss {float(loss):.3f} {time.time() - t00:.0f}s')
                if sc > best:
                    best, best_state, best_b, noimp = sc, {k: v.detach().clone() for k, v in m.state_dict().items()}, b + 1, 0
                else:
                    noimp += 1
                if (best >= ss_stop and noimp >= 2) or noimp >= patience:
                    break
        if best_state is not None:
            m.load_state_dict(best_state)
        t_train = time.time() - t00
        ti = time.time()
        E = embed(allidx)

    nco = (tid >= 0).sum(0)
    lab_t = tid[allidx[:, 1], allidx[:, 0]]
    init = None
    gsf = np.flatnonzero(nco == N)
    if len(gsf):
        runs = np.split(gsf, np.flatnonzero(np.diff(gsf) > 1) + 1)
        br = max(runs, key=len)
        ks = sorted(set(tid[:, br[0]][tid[:, br[0]] >= 0].tolist()))
        if len(ks) == N:
            init = np.stack([E[lab_t == k].mean(0) for k in ks])
    _, cen = kmeans(E, N, init=init, seed=seed)
    dd = np.sqrt(_sqdist(np.asarray(E, np.float64), cen)) + 1e-2
    p = dd ** -7
    p /= p.sum(1, keepdims=True)
    full = np.full((S, T, N), np.nan, np.float16)
    full[allidx[:, 1], allidx[:, 0]] = p.astype(np.float16)
    uf = np.flatnonzero(nco == N)
    uf = uf[np.linspace(0, len(uf) - 1, min(333, len(uf))).astype(int)] if len(uf) else uf
    am = np.nan_to_num(full.astype(np.float32)).argmax(-1)
    uniq = float(np.mean([len(set(am[tid[:, t] >= 0, t].tolist())) == N for t in uf])) if len(uf) else 0.0
    log(f'contrastive: done silhouette {best:.4f} at batch {best_b}, uniqueness {uniq:.3f}, {time.time() - t00:.0f}s')
    return dict(probs=full[None], tid=tid, info=np.array(info), lab=np.full(len(info), -1), mind=mind, bl=bl, N=N,
                gid=c['gid'], log=json.dumps(dict(recipe='contrastive', silhouette=best, best_batch=best_b, hist=hist,
                                                  n_frag=len(frag))),
                uniq=uniq, member_uniq=np.array([uniq]), t_train=t_train, t_inf=time.time() - ti, n_inf=len(allidx),
                T=T, K=1)
