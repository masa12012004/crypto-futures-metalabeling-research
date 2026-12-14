#!/usr/bin/env python3
"""Step 12 - every 4h, score EVERY liquid perp both long and short (80 candidate trades) with a daily re-fitted model.

Outcome of a candidate: 24h hold, stop at 2 x 24h-sigma, full round-trip fee + spread, funding.  The slow model (shallow GBM)
is re-fitted every 24h on the last 180 days of candidates whose outcome is already known - nothing from the future.
Output: data/cand_brain.parquet"""
import sys, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import s8_meter as M
warnings.filterwarnings("ignore")
ROOT = M.ROOT; H, STEP, KS = 24, 4, 2.0
A, PX, SIG, FUND, T = M.A, M.PX, M.SIG, M.FUND, M.T
DIRC = ["mom1", "mom4", "mom24", "res24", "mom72", "mom168", "res168", "mom720", "ou_s72", "ou_s168", "skew168", "semiasym", "imb4", "imb24", "imb168",
        "dma24", "dma168", "donch", "rsi24", "fund", "fund24", "fund168_raw", "fund_d", "peer4", "peer24", "m_r4", "m_r24", "m_r168", "m_btc24",
        "m_btc_rel", "m_fund", "p_rnn", "p_bilstm", "p_gru", "p_encdec", "beta"]
UNS = ["liq_rank", "r2m", "lsig_raw", "lisig", "hurst4", "hurst12", "pk_ts", "volvol", "kurt168", "max168", "min168", "dvsurp", "amihud", "corr_m",
       "m_lsig", "m_vts", "m_disp", "m_breadth", "hod_s", "hod_c"]
F = pd.read_parquet(ROOT / "data/features.parquet", columns=["k", "j"] + [c for c in DIRC if not c.startswith("p_")] + UNS)
F = F[(F.k % STEP == 0) & (F.liq_rank <= 40)]
R = pd.read_parquet(ROOT / "data/preds_rnn.parquet", columns=["k", "j", "p_rnn", "p_bilstm", "p_gru", "p_encdec", "seg"])
F = F.merge(R, on=["k", "j"]); F = F[F.k + H <= T - 1]
F["sig24"] = SIG[F.k.values, F.j.values.astype(int)] * np.sqrt(H)
F = F[np.isfinite(F.sig24) & np.isfinite(PX[F.k.values, F.j.values.astype(int)])]
out = []
for side in (1, -1):
    d = F[["k", "j", "seg", "sig24", "m_r24", "m_r168"] + UNS].copy(); d["side"] = side
    for c in DIRC: d["d_" + c] = (F[c] * side).values
    out.append(d)
D = pd.concat(out, ignore_index=True).sort_values(["k", "j", "side"]).reset_index(drop=True)
k, j, s = D.k.values, D.j.values.astype(int), D.side.values.astype(float)
r, f, held, stopped, mae = M.outcome(k, j, s, KS * D.sig24.values)
D["cost"] = M.COST[j]; D["g"] = r - f - 2 * D.cost; D["x"] = D.g / D.sig24; D["y"] = (D.g > 0).astype(int); D["stopped"] = stopped
D["carry24"] = -s * FUND[k - 1, j] * 24 / D.sig24; D["cost_sig"] = D.cost / D.sig24
D["hmm0"], D["hmm1"] = A["hmm"][k, 0], A["hmm"][k, 1]
FE = [c for c in D.columns if c not in ("k", "j", "seg", "g", "x", "y", "stopped", "cost", "m_r24", "m_r168")]
X = D[FE].values.astype(np.float32); y = D.y.values; p = np.full(len(D), np.nan); pe = np.full(len(D), np.nan)
k0 = int(k.min()) + 45 * 24; t0 = time.time(); imp = np.zeros(len(FE)); n = 0
for t in range(k0, int(k.max()) + 1, 24):
    tr = (k <= t - H) & (k > t - H - 180 * 24); te = (k >= t) & (k < t + 24)
    if not te.any(): continue
    m = lgb.LGBMClassifier(n_estimators=60, max_depth=3, num_leaves=8, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                           min_child_samples=150, reg_lambda=5.0, random_state=0, verbose=-1, n_jobs=3).fit(X[tr], y[tr])
    p[te] = m.predict_proba(X[te])[:, 1]; imp += m.booster_.feature_importance("gain"); n += 1
    if n % 100 == 0: print(f"  fit {n} k={t} {time.time() - t0:.0f}s", flush=True)
D["p_gbm"] = p
D.to_parquet(ROOT / "data/cand_brain.parquet")
pd.Series(imp / n, index=FE).sort_values(ascending=False).to_csv(ROOT / "data/brain_gbm_importance.csv")
V = D[D.p_gbm.notna()]
print(V.groupby("seg").apply(lambda g: pd.Series({"n": len(g), "base_win": g.y.mean(), "top5_win": g.sort_values("p_gbm").groupby("k").tail(5).y.mean(),
                                                   "top5_g_bps": g.sort_values("p_gbm").groupby("k").tail(5).g.mean() * 1e4, "all_g_bps": g.g.mean() * 1e4})).round(3))
