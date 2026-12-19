#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MAICA scoring functions.

Feature layout (31 dims):
    28 dims: log-probabilities of A/B/C/D for arms A0..A6
    (A5 is reversed into original option order before taking the vector)
    3 dims : ag5 (A0..A4 all equal), pos (A0==A5), wrd (A0==A6)
"""
import numpy as np
import torch
import torch.nn as nn

ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
LET = "ABCD"
COVS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def feats(rows):
    """rows: list of dicts with 'gold' and 'arms': {arm: {'answer', 'p_vec'}}."""
    n = len(rows)
    y = np.array([1 if r["arms"]["A0"]["answer"] == r["gold"] else 0 for r in rows])
    A = {a: np.array([r["arms"][a]["answer"] for r in rows]) for a in ARMS}
    ag5 = np.array([1.0 if len({A[a][i] for a in ARMS[:5]}) == 1 else 0.0 for i in range(n)])
    pos = (A["A5"] == A["A0"]).astype(float)
    wrd = (A["A6"] == A["A0"]).astype(float)
    LP = np.zeros((n, 28))
    for j, a in enumerate(ARMS):
        for i, r in enumerate(rows):
            pv = (r["arms"].get(a) or {}).get("p_vec")
            v = np.array([pv.get(c, 0.0) for c in LET], float) if pv else np.full(4, 0.25)
            v = v / max(v.sum(), 1e-9)
            if a == "A5":
                v = v[::-1]
            LP[i, 4 * j:4 * j + 4] = v
    X = np.hstack([np.log(np.maximum(LP, 1e-12)), np.stack([ag5, pos, wrd], 1)])
    info = {"ag5": ag5, "pos": pos, "wrd": wrd, "msp": LP[:, 0:4].max(1)}
    return X.astype(np.float32), y.astype(np.float32), info


class MLP(nn.Module):
    def __init__(self, d, h=(128, 64), drop=0.3):
        super().__init__()
        layers, prev = [], d
        for u in h:
            layers += [nn.Linear(prev, u), nn.ReLU(), nn.Dropout(drop)]
            prev = u
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(X_train, y_train, h=(128, 64), drop=0.3, epochs=300, lr=1e-3, seed=0):
    """Train MAICA-MLP scorer. Returns (model, mu, sd) for inference."""
    torch.manual_seed(seed)
    X = np.asarray(X_train, np.float32)
    y = np.asarray(y_train, np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = MLP(X.shape[1], h=h, drop=drop)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy((X - mu) / sd)
    yt = torch.from_numpy(y)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(m(xt), yt)
        loss.backward()
        opt.step()
    m.eval()
    return m, mu, sd


def predict_mlp(model, mu, sd, X):
    with torch.no_grad():
        x = torch.from_numpy(((np.asarray(X, np.float32) - mu) / sd))
        return model(x).numpy()


def free_score(ag5, pos, wrd, msp):
    """MAICA-Free score: 1.0*g + 0.5*p + 0.6*w + 0.1*MSP."""
    return (1.0 * np.asarray(ag5, float) + 0.5 * np.asarray(pos, float)
            + 0.6 * np.asarray(wrd, float) + 0.1 * np.asarray(msp, float))


def curve(lab, sc):
    o = np.argsort(-np.asarray(sc, float), kind="mergesort")
    lo = np.asarray(lab, float)[o]
    n = len(lo)
    return np.array([lo[:max(1, int(n * c))].mean() for c in COVS])


def auroc(lab, sc):
    lab = np.asarray(lab, float)
    sc = np.asarray(sc, float)
    o = np.argsort(sc, kind="mergesort")
    ss = sc[o]
    rk = np.empty(len(sc))
    i = 0
    while i < len(sc):
        j = i
        while j + 1 < len(sc) and ss[j + 1] == ss[i]:
            j += 1
        rk[o[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    P = lab.sum()
    N = len(lab) - P
    if P == 0 or N == 0:
        return 0.5
    return float((rk[lab == 1].sum() - P * (P + 1) / 2.0) / (P * N))


def folds_by(strata, k=5, seed=7):
    rng = np.random.default_rng(seed)
    f = np.zeros(len(strata), int)
    for s in sorted(set(strata.tolist())):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            f[j] = i % k
    return f


def cv_scores(X, y, folds, h=(128, 64), drop=0.3):
    oof = np.zeros(len(y), np.float32)
    for f in sorted(set(folds.tolist())):
        tr = folds != f
        te = folds == f
        m, mu, sd = fit_mlp(X[tr], y[tr], h=h, drop=drop, seed=int(f))
        oof[te] = predict_mlp(m, mu, sd, X[te])
    return oof
