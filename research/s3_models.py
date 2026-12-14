#!/usr/bin/env python3
"""Step 3 - walk-forward models.  For every 30-day test fold, using ONLY data that ends >= 24h before it:

  * 3-state Gaussian hidden Markov model on the market factor (Baum-Welch EM), forward-FILTERED
    regime probabilities (no smoothing => no look-ahead)                       [Koki et al. 2019/2020]
  * LightGBM regression on a cross-sectional rank/z target                     [Yang 2025; Bysik-Slepaczuk 2026]
  * multi-scale Inception-TCN (dilations 1,2,4 + channel attention) trained with
    GMADL (direction-aware loss) + pairwise ranking loss                       [Yousefnezhad 2026; Bieganowski 2026]

Predictions are written only for test rows, so data/preds.parquet is purely out-of-sample.
"""
import sys, time, gc, warnings
import numpy as np, pandas as pd, lightgbm as lgb, torch, torch.nn as nn, torch.nn.functional as Fn
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
H, STEP, L = 24, 4, 96                  # label horizon, rebalance grid, TCN look-back (hours)
FOLD, TRAIN_MAX, VAL_FRAC = 30 * 24, 365 * 24, 0.15
SEED = 7
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(3)

A = np.load(ROOT / "data/arrays.npz")
grid, chan, hmm_obs = A["grid"], A["chan"], A["hmm"]
D = pd.read_parquet(ROOT / "data/features.parquet")
# target for the trees: cross-sectional z-score of the SIMPLE beta-residual 24h return (PnL is earned in simple returns)
simple = np.expm1(D.y_res.values.astype(np.float64))
g = pd.Series(simple).groupby(D.k.values)
D["y_s"] = ((simple - g.transform("mean").values) / g.transform("std").values).clip(-5, 5).astype(np.float32)
DROP = {"k", "j", "y_z", "y_rank", "y_res", "y_raw", "y_s", "liq_rank"}
FEATS = [c for c in D.columns if c not in DROP] + ["hmm0", "hmm1", "hmm2"]


# ------------------------------------------------------------------ hidden Markov model
class GaussianHMM:
    """K-state HMM with diagonal Gaussian emissions.  EM (Baum-Welch) with scaled forward-backward."""

    def __init__(self, K=3, iters=30):
        self.K, self.iters = K, iters

    def _logb(self, X):
        return -0.5 * (((X[:, None, :] - self.mu[None]) ** 2) / self.var[None] + np.log(2 * np.pi * self.var[None])).sum(2)

    def _forward(self, B):
        T = len(B); al = np.zeros((T, self.K)); c = np.zeros(T)
        a = self.pi * B[0]; c[0] = a.sum(); al[0] = a / c[0]
        for t in range(1, T):
            a = (al[t - 1] @ self.A) * B[t]; c[t] = a.sum() + 1e-300; al[t] = a / c[t]
        return al, c

    def fit(self, X):
        T, K = len(X), self.K
        order = np.argsort(X[:, 1]); parts = np.array_split(order, K)        # initialise by volatility terciles
        self.mu = np.array([X[p].mean(0) for p in parts]); self.var = np.array([X[p].var(0) + 1e-8 for p in parts])
        self.A = np.full((K, K), 0.02 / (K - 1)); np.fill_diagonal(self.A, 0.98); self.pi = np.full(K, 1.0 / K)
        for _ in range(self.iters):
            lb = self._logb(X); B = np.exp(lb - lb.max(1, keepdims=True))
            al, c = self._forward(B)
            be = np.ones((T, K))
            for t in range(T - 2, -1, -1):
                be[t] = (self.A @ (B[t + 1] * be[t + 1])) / c[t + 1]
            gam = al * be; gam /= gam.sum(1, keepdims=True)
            xi = (al[:-1, :, None] * self.A[None] * (B[1:] * be[1:])[:, None, :] / c[1:, None, None]).sum(0)
            self.A = xi / xi.sum(1, keepdims=True); self.pi = gam[0]
            w = gam.sum(0)
            self.mu = (gam.T @ X) / w[:, None]
            self.var = (gam.T @ (X ** 2)) / w[:, None] - self.mu ** 2 + 1e-8
        o = np.argsort(self.mu[:, 1])                                       # state 0 = calm ... K-1 = turbulent
        self.mu, self.var, self.A, self.pi = self.mu[o], self.var[o], self.A[o][:, o], self.pi[o]
        return self

    def filter(self, X):
        lb = self._logb(X); B = np.exp(lb - lb.max(1, keepdims=True))
        return self._forward(B)[0]


# ------------------------------------------------------------------ multi-scale TCN
class Inception(nn.Module):
    def __init__(self, ch=32, bott=16):
        super().__init__()
        self.bott = nn.Conv1d(ch, bott, 1)
        self.br = nn.ModuleList([nn.Conv1d(bott, bott, 3, dilation=d) for d in (1, 2, 4)])
        self.fuse = nn.Conv1d(3 * bott, ch, 1)
        self.se = nn.Sequential(nn.Linear(ch, ch // 4), nn.ReLU(), nn.Linear(ch // 4, ch), nn.Sigmoid())
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        z = Fn.relu(self.bott(x))
        z = torch.cat([Fn.relu(c(Fn.pad(z, (2 * d, 0)))) for c, d in zip(self.br, (1, 2, 4))], 1)   # causal padding
        z = self.drop(self.fuse(z))
        z = z * self.se(z.mean(2))[:, :, None]                                                     # channel attention
        return Fn.relu(x + z)


class MSTCN(nn.Module):
    def __init__(self, cin=8, ch=32):
        super().__init__()
        self.stem = nn.Conv1d(cin, ch, 1)
        self.blocks = nn.ModuleList([Inception(ch) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(2 * ch, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                       # x: [B, L, C]
        z = self.stem(x.transpose(1, 2))
        for i, b in enumerate(self.blocks):
            z = b(z)
            if i < 2: z = Fn.avg_pool1d(z, 2)
        return self.head(torch.cat([z.mean(2), z[:, :, -1]], 1)).squeeze(1)


def gmadl(pred, y, a=3.0, b=1.0):
    """Generalised Mean Absolute Directional Loss: rewards getting the SIGN right, weighted by |y|^b."""
    return -((torch.sigmoid(a * pred * y) - 0.5) * y.abs().pow(b)).mean()


def pair_rank(pred, y, tid):
    """Pairwise logistic ranking loss over pairs in the same cross-section (same timestamp)."""
    m = (tid[:, None] == tid[None, :]) & (y[:, None] > y[None, :] + 0.5)
    if m.sum() == 0: return pred.sum() * 0
    return Fn.softplus(-(pred[:, None] - pred[None, :]))[m].mean()


def windows(k, j):
    idx = k[:, None] + np.arange(-L, 0)[None, :]
    return torch.from_numpy(chan[idx, j[:, None], :])


def train_tcn(net, k, j, y, epochs):
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    uk = np.unique(k); pos = {}
    order = np.argsort(k, kind="stable"); ks = k[order]
    bounds = np.searchsorted(ks, uk), np.searchsorted(ks, uk, side="right")
    net.train()
    for ep in range(epochs):
        perm = np.random.permutation(len(uk)); tot = 0.0; nb = 0
        for b0 in range(0, len(perm), 12):                                   # 12 cross-sections per batch
            sel = np.concatenate([order[bounds[0][u]:bounds[1][u]] for u in perm[b0:b0 + 12]])
            x, yy, tid = windows(k[sel], j[sel]), torch.from_numpy(y[sel]), torch.from_numpy(k[sel].astype(np.int64))
            p = net(x)
            loss = gmadl(p, yy) + 0.5 * pair_rank(p, yy, tid)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            tot += loss.item(); nb += 1
        print(f"      tcn epoch {ep} loss {tot / nb:.4f}", flush=True)


@torch.no_grad()
def predict_tcn(net, k, j):
    net.eval(); out = np.empty(len(k), np.float32)
    for s in range(0, len(k), 4096):
        out[s:s + 4096] = net(windows(k[s:s + 4096], j[s:s + 4096])).numpy()
    return out


def cs_ic(k, p, y):
    d = pd.DataFrame({"k": k, "p": p, "y": y})
    return d.groupby("k").apply(lambda g: g.p.rank().corr(g.y.rank()) if len(g) > 10 else np.nan).mean()


# ------------------------------------------------------------------ walk-forward
k_all = D.k.values
first_test = int(np.searchsorted(grid, pd.Timestamp("2025-01-01").timestamp()))
T = len(grid)
net = MSTCN()
preds, foldlog = [], []
ROUNDS = 300
LGB = dict(objective="regression", learning_rate=0.02, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.6,
           bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0, max_bin=63, verbose=-1, num_threads=3, seed=SEED)
for fi, ts in enumerate(range(first_test, T, FOLD)):
    t0 = time.time()
    te = min(ts + FOLD, T)
    tr0 = max(L + 1, ts - TRAIN_MAX)
    tr1 = ts - H - 1                                   # purge: last training label ends before the test fold starts
    va0 = int(tr1 - VAL_FRAC * (tr1 - tr0))
    # --- regimes
    ho = np.nan_to_num(hmm_obs[tr0:tr1], nan=-99.0)
    hm = GaussianHMM().fit(ho[ho[:, 1] > -9.0])          # skip the warm-up span where the market factor is undefined
    filt = np.zeros((T, 3), np.float32)
    hx = np.nan_to_num(hmm_obs[tr0:te]); hx[:, 1] = np.maximum(hx[:, 1], -9.0)
    filt[tr0:te] = hm.filter(hx)
    in_fold = (k_all >= tr0) & (k_all < te)
    S = D[in_fold].copy()
    for s_ in range(3): S["hmm%d" % s_] = filt[S.k.values, s_]
    lab = S.y_s.notna().values
    kk = S.k.values
    m_tr = lab & (kk < va0 - H) & (kk % 2 == 0)
    m_va = lab & (kk >= va0) & (kk <= tr1 - H) & (kk % STEP == 0)
    m_te = (kk >= ts) & (kk % STEP == 0)
    # --- gradient-boosted trees
    dtr = lgb.Dataset(S.loc[m_tr, FEATS], S.loc[m_tr, "y_s"], free_raw_data=True)
    bst = lgb.train(LGB, dtr, ROUNDS)                     # fixed a priori: early stopping on a ~50-day slice is noise
    p_va_l, p_te_l = bst.predict(S.loc[m_va, FEATS]), bst.predict(S.loc[m_te, FEATS])
    imp = pd.Series(bst.feature_importance("gain"), FEATS)
    # --- TCN (warm-started from the previous fold: it has only ever seen older data)
    m_tr4 = lab & (kk < va0 - H) & (kk % STEP == 0)
    jj = S.j.values.astype(np.int64)
    yt = S.y_z.values.astype(np.float32)
    train_tcn(net, kk[m_tr4].astype(np.int64), jj[m_tr4], yt[m_tr4], epochs=4 if fi == 0 else 2)
    p_va_t = predict_tcn(net, kk[m_va].astype(np.int64), jj[m_va])
    p_te_t = predict_tcn(net, kk[m_te].astype(np.int64), jj[m_te])
    yv = S.loc[m_va, "y_s"].values
    z = lambda k_, p_: (p_ - pd.Series(p_).groupby(k_).transform("mean").values) / (pd.Series(p_).groupby(k_).transform("std").values + 1e-9)
    ens_va = 0.5 * z(kk[m_va], p_va_l) + 0.5 * z(kk[m_va], p_va_t)
    ic_l, ic_t, ic_e = cs_ic(kk[m_va], p_va_l, yv), cs_ic(kk[m_va], p_va_t, yv), cs_ic(kk[m_va], ens_va, yv)
    out = S.loc[m_te, ["k", "j", "liq_rank", "y_res", "y_raw", "y_s"]].copy()
    out["p_lgb"], out["p_tcn"], out["fold"] = z(kk[m_te], p_te_l), z(kk[m_te], p_te_t), fi
    for s_ in range(3): out["hmm%d" % s_] = filt[out.k.values, s_]
    preds.append(out)
    foldlog.append(dict(fold=fi, test_start=str(pd.to_datetime(grid[ts], unit="s"))[:10], n_train=int(m_tr.sum()),
                        rounds=ROUNDS, val_ic_lgb=ic_l, val_ic_tcn=ic_t, val_ic_ens=ic_e,
                        hmm_sig=np.round(np.exp(hm.mu[:, 1]) * np.sqrt(8760), 2).tolist(),
                        top_feats=imp.sort_values(ascending=False).index[:8].tolist()))
    print(f"fold {fi:2d} {foldlog[-1]['test_start']} train {m_tr.sum():7d} "
          f"valIC lgb {ic_l:.4f} tcn {ic_t:.4f} ens {ic_e:.4f}  hmm ann.vol {foldlog[-1]['hmm_sig']}  {time.time() - t0:.0f}s", flush=True)
    pd.concat(preds).to_parquet(ROOT / "data/preds.parquet"); pd.DataFrame(foldlog).to_json(ROOT / "data/foldlog.json", orient="records", indent=1)
    del S, dtr; gc.collect()
print("done")
