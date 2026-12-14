#!/usr/bin/env python3
"""Step 8 - candidate trades + the PROBABILITY METER (prequential, retrained every RETRAIN hours).

Three "proposers" put forward trades every 4h on the 40 most liquid perps (long the top 8, short the bottom 8, 24h hold):
    mom   naive 7-day momentum
    mom2  7-day momentum that skips the last 24h and is divided by volatility
    rnn   the online recurrent brain of step 6 (BiLSTM + GRU + encoder-decoder)

For every proposed trade we simulate the unit-notional outcome with a deterministic 3-sigma stop, fees, spread and funding.
The meter is a shallow gradient-boosted classifier (depth 3, 60 trees, lr 0.05 - Luo 2026) that predicts P(trade ends
profitable) from the state of the market, the coin and the proposers.  It is trained ONLY on trades that have already
closed, re-fitted every RETRAIN hours, isotonic-calibrated on its own past out-of-sample predictions, and for each
probability bucket it measures on closed trades
    lam_K   Kelly-optimal leverage in volatility units      argmax E log(1 + lam * x),  x = net return / 24h sigma
    lam_FH  Foster-Hart critical leverage                    E log(1 + lam * x) = 0  (beyond this, ruin is certain)
Output: data/trades.parquet (one row per proposed trade, with the meter reading it had at the time).
"""
import os, sys, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
H, STEP, Q, TOPN = 24, 4, 8, 40
FEE, SLIP, KS = 0.0005 * 1.18, 0.0010, 3.0
RETRAIN = int(os.environ.get("RETRAIN", 24)); WINDOW = 270 * 24; WARM = 45 * 24; CALW = 90 * 24
BINS = np.array([0.0, 0.44, 0.47, 0.49, 0.51, 0.53, 0.55, 0.58, 0.62, 1.0])

A = np.load(ROOT / "data/arrays.npz"); Pn = np.load(ROOT / "data/panel_1h.npz")
grid, syms, PX, FUND, SIG = A["grid"], A["symbols"], A["PX"], A["funding"], A["sig"]
HI, LO = Pn["high"].astype(float), Pn["low"].astype(float)
assert (Pn["symbols"] == syms).all()
T, N = PX.shape
snap = pd.read_csv(ROOT / "data/ticker_snapshot.csv").set_index("symbol").spread_bps
HALF = np.array([max(snap.get(s, 20.0) / 2, 0.5) / 1e4 for s in syms]); COST = FEE + HALF


def outcome(k, j, side, d):
    """Unit-notional trade entered at the open of bar k, held H hours, stop at adverse move d.  Returns (price return for the
    side incl. stop slippage, funding paid, hours held, stopped flag, worst adverse move seen)."""
    n = len(k); hh = np.arange(H + 1)
    kk = np.minimum(k[:, None] + hh[None, :], T - 1)
    O = PX[kk, j[:, None]]; e = O[:, 0]
    O = pd.DataFrame(O).ffill(axis=1).values                     # delisted mid-trade: exit at the last price
    hi = np.where(np.isfinite(HI[kk[:, :H], j[:, None]]), HI[kk[:, :H], j[:, None]], O[:, :H])
    lo = np.where(np.isfinite(LO[kk[:, :H], j[:, None]]), LO[kk[:, :H], j[:, None]], O[:, :H])
    s = side[:, None]
    a_open = s * (O / e[:, None] - 1)                            # P&L of the side at each open
    a_ext = np.where(s > 0, lo / e[:, None] - 1, -(hi / e[:, None] - 1))
    a_ext = np.minimum(a_ext, a_open[:, :H])
    hit = a_ext <= -d[:, None]
    stopped = hit.any(1); h_hit = np.where(stopped, hit.argmax(1), H)
    r = a_open[:, H].copy()
    ii = np.nonzero(stopped)[0]
    r[ii] = np.minimum(a_open[ii, h_hit[ii]], -d[ii]) - SLIP
    held = np.where(stopped, h_hit + 1, H)
    f = FUND[kk[:, :H], j[:, None]] * (hh[None, :H] < held[:, None])
    return r, side * f.sum(1), held, stopped, a_ext.min(1)


def crit_lev(x, lam_max=400.0):
    """Kelly and Foster-Hart leverage (in units of 1/sigma) for a sample of standardised net returns x."""
    if len(x) < 150 or x.mean() <= 0: return 0.0, 0.0
    hi = min(lam_max, 0.98 / max(-x.min(), 1e-9))
    lam = np.linspace(0, hi, 200)[1:]
    gr = np.log1p(np.outer(lam, x)).mean(1)
    ik = gr.argmax()
    if gr[ik] <= 0: return 0.0, 0.0
    neg = np.nonzero(gr[ik:] <= 0)[0]
    return float(lam[ik]), float(lam[ik + neg[0]] if len(neg) else hi)


def build():
    cols = ["k", "j", "liq_rank", "mom1", "mom4", "mom24", "res24", "mom72", "mom168", "res168", "mom720", "beta", "r2m", "lsig_raw", "lisig",
            "ou_s72", "ou_s168", "hurst4", "hurst12", "pk_ts", "volvol", "skew168", "kurt168", "max168", "min168", "semiasym", "dvsurp",
            "amihud", "imb4", "imb24", "imb168", "dma24", "dma168", "donch", "rsi24", "corr_m", "fund", "fund24", "fund168_raw", "fund_d",
            "peer4", "peer24", "m_r4", "m_r24", "m_r168", "m_lsig", "m_vts", "m_disp", "m_breadth", "m_fund", "m_btc24", "m_btc_rel", "hod_s", "hod_c"]
    F = pd.read_parquet(ROOT / "data/features.parquet", columns=cols)
    F = F[(F.k % STEP == 0) & (F.liq_rank <= TOPN)]
    R = pd.read_parquet(ROOT / "data/preds_rnn.parquet", columns=["k", "j", "p_rnn", "p_bilstm", "p_gru", "p_encdec", "seg"])
    F = F.merge(R, on=["k", "j"], how="inner")
    F = F[F.k + H <= T - 1].reset_index(drop=True)
    k, j = F.k.values, F.j.values.astype(int)
    lp = np.log(PX)
    F["s_mom"] = lp[k, j] - lp[k - 168, j]
    F["s_mom2"] = (lp[k - 24, j] - lp[k - 168, j]) / (SIG[k, j] * 12.0)
    F["s_rnn"] = F.p_rnn
    F["sig24"] = SIG[k, j] * np.sqrt(H)
    F = F[np.isfinite(F.sig24) & np.isfinite(PX[k, j])]
    out = []
    for sl_id, sl in enumerate(("mom", "mom2", "rnn")):
        s = F["s_" + sl]; g = s.groupby(F.k)
        n = g.transform("count"); rk = g.rank(method="first"); z = (s - g.transform("mean")) / (g.transform("std") + 1e-12)
        for side, m in ((1, rk > n - Q), (-1, rk <= Q)):
            d = F[m & (n >= 24) & s.notna()].copy()
            d["sleeve"], d["sl_id"], d["side"], d["strength"] = sl, sl_id, side, (z[d.index] * side).clip(-5, 5)
            out.append(d)
    D = pd.concat(out, ignore_index=True)
    k, j, side = D.k.values, D.j.values.astype(int), D.side.values.astype(float)
    r, f, held, stopped, mae = outcome(k, j, side, KS * D.sig24.values)
    D["r_px"], D["fund_paid"], D["held"], D["stopped"], D["mae"] = r, f, held, stopped, mae
    D["cost"] = COST[j]
    D["g"] = D.r_px - D.fund_paid - D.cost                    # one round trip at half cost: positions that persist roll without trading
    r0, f0, *_ = outcome(k, j, side, np.full(len(D), 9.9))
    D["g_nostop"] = r0 - f0 - D.cost
    D["x"] = D.g / D.sig24; D["y"] = (D.g > 0).astype(int)
    # ---- meter inputs: directional features are signed by the side of the trade
    for c in ("mom1", "mom4", "mom24", "res24", "mom72", "mom168", "res168", "mom720", "ou_s72", "ou_s168", "skew168", "semiasym", "imb4", "imb24",
              "imb168", "dma24", "dma168", "donch", "rsi24", "fund", "fund24", "fund168_raw", "fund_d", "peer4", "peer24", "m_r4", "m_r24",
              "m_r168", "m_btc24", "m_btc_rel", "m_fund", "p_rnn", "p_bilstm", "p_gru", "p_encdec", "beta"):
        D["d_" + c] = D[c] * D.side
    D["carry24"] = -D.side * FUND[k - 1, j] * 24 / D.sig24      # expected funding received, in sigma units
    D["cost_sig"] = D.cost / D.sig24
    D["agree"] = D.groupby(["k", "j"]).side.transform("sum") * D.side   # how many proposers want the same thing
    hm = A["hmm"]; D["hmm0"], D["hmm1"] = hm[k, 0], hm[k, 1]
    # trust by realised P&L: what did this proposer's closed trades on this side earn over the last 7 / 30 days?
    ks = np.sort(D.k.unique())
    for key, nm in ((["sl_id", "side"], "tr"), (["sl_id"], "trs")):
        m = D.groupby(key + ["k"]).x.mean().unstack(key).reindex(ks)
        for w, lab in ((42, "7"), (180, "30")):
            t = m.rolling(w, min_periods=12).mean().shift(H // STEP).stack(key, future_stack=True).rename(nm + lab).reset_index()
            D = D.merge(t, on=key + ["k"], how="left")
    return D.sort_values(["k", "sl_id", "side", "j"]).reset_index(drop=True)


FEATS = None


def meter(D):
    global FEATS
    drop = {"k", "j", "sleeve", "seg", "r_px", "fund_paid", "held", "stopped", "mae", "cost", "g", "g_nostop", "x", "y", "s_mom", "s_mom2", "s_rnn",
            "p_rnn", "p_bilstm", "p_gru", "p_encdec", "mom1", "mom4", "mom24", "res24", "mom72", "mom168", "res168", "mom720", "ou_s72", "ou_s168",
            "skew168", "semiasym", "imb4", "imb24", "imb168", "dma24", "dma168", "donch", "rsi24", "fund", "fund24", "fund168_raw", "fund_d",
            "peer4", "peer24", "m_r4", "m_r24", "m_r168", "m_btc24", "m_btc_rel", "m_fund", "beta"}
    FEATS = [c for c in D.columns if c not in drop]
    X = D[FEATS].values.astype(np.float32); y = D.y.values; k = D.k.values; x = D.x.values
    p_raw = np.full(len(D), np.nan); p = np.full(len(D), np.nan); lamK = np.full(len(D), np.nan); lamFH = np.full(len(D), np.nan)
    base = np.full(len(D), np.nan)
    k0 = int(k.min()) + WARM; t0 = time.time(); imp = np.zeros(len(FEATS)); nfit = 0
    for t in range(k0, int(k.max()) + 1, RETRAIN):
        tr = (k <= t - H) & (k > t - H - WINDOW); te = (k >= t) & (k < t + RETRAIN)
        if not te.any(): continue
        pr = np.zeros(te.sum())
        for seed in range(3):
            m = lgb.LGBMClassifier(n_estimators=60, max_depth=3, num_leaves=8, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.7, min_child_samples=150, reg_lambda=5.0, random_state=seed, verbose=-1, n_jobs=3)
            m.fit(X[tr], y[tr]); pr += m.predict_proba(X[te])[:, 1] / 3; imp += m.booster_.feature_importance("gain"); nfit += 1
        p_raw[te] = pr; base[te] = y[tr].mean()
        cal = (k <= t - H) & (k > t - H - CALW) & np.isfinite(p_raw)       # past OUT-OF-SAMPLE readings whose trades have closed
        if cal.sum() >= 3000:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_raw[cal], y[cal])
            pc = 0.5 * iso.predict(pr) + 0.5 * pr; pcal_hist = 0.5 * iso.predict(p_raw[cal]) + 0.5 * p_raw[cal]
            b_hist = np.digitize(pcal_hist, BINS[1:-1]); b_new = np.digitize(pc, BINS[1:-1]); xc = x[cal]
            tab = {b: crit_lev(xc[b_hist >= b]) for b in range(len(BINS) - 1)}      # "at least this confident": monotone, more data
            lamK[te] = [tab[b][0] for b in b_new]; lamFH[te] = [tab[b][1] for b in b_new]
        else:
            pc = pr; lamK[te] = 0.0; lamFH[te] = 0.0
        p[te] = pc
        if (t - k0) % (RETRAIN * 60) == 0: print(f"  k={t} train={tr.sum()} elapsed {time.time() - t0:.0f}s", flush=True)
    D["p_raw"], D["p"], D["lamK"], D["lamFH"], D["base"] = p_raw, p, lamK, lamFH, base
    pd.Series(imp / max(nfit, 1), index=FEATS).sort_values(ascending=False).to_csv(ROOT / f"data/meter_importance_{RETRAIN}.csv")
    return D


if __name__ == "__main__":
    cache = ROOT / "data/trades_raw.parquet"
    if cache.exists() and "rebuild" not in sys.argv: D = pd.read_parquet(cache)
    else: D = build(); D.to_parquet(cache)
    print("proposed trades", len(D), D.groupby(["sleeve", "side"]).size().to_dict())
    print(D.groupby(["seg", "sleeve"]).agg(win=("y", "mean"), g_bps=("g", lambda v: v.mean() * 1e4), nostop_bps=("g_nostop", lambda v: v.mean() * 1e4),
                                           stopped=("stopped", "mean")).round(3).to_string())
    D = meter(D)
    D.to_parquet(ROOT / f"data/trades_{RETRAIN}.parquet")
    M = D[D.p.notna()]
    ll = lambda y, q: float(-(y * np.log(q.clip(1e-6, 1 - 1e-6)) + (1 - y) * np.log((1 - q).clip(1e-6, 1 - 1e-6))).mean())
    for s in ("train", "test", "validation"):
        m = M[M.seg == s]
        print(f"{s:10s} n={len(m):6d} logloss meter {ll(m.y, m.p):.4f} vs base-rate {ll(m.y, m.base):.4f} | Brier {((m.p - m.y) ** 2).mean():.4f} vs {((m.base - m.y) ** 2).mean():.4f}")
        b = pd.cut(m.p, BINS)
        print(m.groupby(b, observed=True).agg(n=("y", "size"), p_said=("p", "mean"), won=("y", "mean"), g_bps=("g", lambda v: v.mean() * 1e4),
                                              lamK=("lamK", "mean"), lamFH=("lamFH", "mean")).round(3).to_string())
