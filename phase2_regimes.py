#!/usr/bin/env python3
"""
PHASE 2 - Regime detection
==========================

    python phase2_regimes.py

Input : phase1_features/features/*.parquet
Output -> phase2_regimes/
    regimes/<SYMBOL>.parquet   per-minute regime columns for that symbol
    market_regime.parquet      per-minute market (BTC) regime
    regime_summary.csv         occupancy / duration / descriptive stats
    hmm_transition.csv         average filtered transition matrix

Regime layers (all computed from trailing information only)
-----------------------------------------------------------
1. Volatility regime  (per symbol): percentile of 4h realised vol inside its own
   trailing 7-day distribution -> low / mid / high.
2. Trend regime       (per symbol): rolling OLS t-stat of log price (120 bars)
   confirmed by the Kaufman efficiency ratio -> down / range / up.
3. Session            : asia / europe / us / late (UTC clock).
4. Market state (HMM) : 3-state Gaussian HMM on BTC 15-minute [return, log RV],
   refit daily on a trailing 30-day window, states ordered by volatility.
5. Change-point       : Bayesian online change-point detection (Adams & MacKay
   2007) on BTC 15-minute returns -> P(change now), expected run length.
6. Market bias        : BTC trend t-stat x cross-sectional breadth ->
   risk_off / neutral / risk_on.

The critical correctness point: hmmlearn's predict() uses Viterbi and
predict_proba() uses forward-backward. Both condition on the WHOLE sequence,
i.e. on the future. Here the state probabilities come from a hand-written
forward filter, P(s_t | x_1..x_t), which is the only version usable in a
backtest or live.
"""

from __future__ import annotations

import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

import config as C
from common import get_logger, save_parquet, timed

warnings.filterwarnings("ignore")
OUT = C.P2_DIR
REG_DIR = OUT / "regimes"
FEAT_DIR = C.P1_DIR / "features"
log = get_logger("phase2", OUT / "phase2.log")

VOL_NAMES = {0: "lowvol", 1: "midvol", 2: "highvol"}
TREND_NAMES = {0: "down", 1: "range", 2: "up"}
BIAS_NAMES = {0: "risk_off", 1: "neutral", 2: "risk_on"}
HMM_NAMES = {0: "calm", 1: "normal", 2: "turbulent"}

# Why not the OLS t-stat? Regressing a random walk on time is the classic
# spurious-trend regression (Phillips 1986): the t-stat grows like sqrt(n) even
# with no drift - on this data median |t120| is ~10. So the regime uses the
# efficiency ratio, whose null is known: for a driftless Gaussian walk
# E[ER_n] ~ 1/sqrt(n) (0.09 at n=120; observed median 0.07-0.08). Trend is
# declared at twice the null, a threshold derived from theory, not fit to data.
TREND_ER = 2.0 / np.sqrt(120)


# ------------------------------------------------------------ per symbol
def symbol_regimes(f: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame(index=f.index)
    pct = f["rv240"].astype(float).rolling(7 * C.BARS_PER_DAY, min_periods=C.BARS_PER_DAY).rank(pct=True)
    vr = np.where(pct < 1 / 3, 0, np.where(pct > 2 / 3, 2, 1))
    r["vol_regime"] = np.where(pct.isna(), 1, vr).astype(np.int8)
    r["vol_pct"] = pct.astype(np.float32)

    t, er = f["trend_t120"].astype(float), f["er120"].astype(float)
    tr = np.where((er > TREND_ER) & (t > 0), 2, np.where((er > TREND_ER) & (t < 0), 0, 1))
    r["trend_regime"] = tr.astype(np.int8)
    r["session"] = f["session"].astype(np.int8)
    # One integer per (trend, vol, session) cell: 3 x 3 x 4 = 36 cells.
    r["regime_key"] = (r["trend_regime"] * 12 + r["vol_regime"] * 4 + r["session"]).astype(np.int8)
    return r


# -------------------------------------------------------------- HMM
def _forward_filter(model, X: np.ndarray) -> np.ndarray:
    """P(s_t | x_1..x_t) for every t. Uses only the past at each step."""
    logB = model._compute_log_likelihood(X)
    logA = np.log(model.transmat_ + 1e-300)
    la = np.log(model.startprob_ + 1e-300) + logB[0]
    la -= logsumexp(la)
    out = np.empty_like(logB)
    out[0] = la
    for t in range(1, len(X)):
        la = logsumexp(la[:, None] + logA, axis=0) + logB[t]
        la -= logsumexp(la)
        out[t] = la
    return np.exp(out)


def btc_15m(mf: pd.DataFrame) -> pd.DataFrame:
    """15-minute bars keyed by the LAST 1m index in the group (when it is known)."""
    g = mf.index.floor("15min")
    lr = np.log(mf["close"].astype(float))
    r1 = lr.diff().fillna(0.0)
    df = pd.DataFrame({"r": r1, "r2": r1 * r1, "t": mf.index}, index=mf.index)
    agg = df.groupby(g).agg(r=("r", "sum"), rv=("r2", "sum"), t_last=("t", "max"), n=("r", "size"))
    agg = agg[agg["n"] >= 10]
    agg["lrv"] = np.log(agg["rv"] + 1e-10)
    return agg.set_index("t_last")[["r", "lrv"]]


def hmm_walkforward(b15: pd.DataFrame, n_states: int = 3, train_days: int = 30,
                    min_train_days: int = 7) -> pd.DataFrame:
    from hmmlearn.hmm import GaussianHMM

    X_all = b15[["r", "lrv"]].values
    idx = b15.index
    days = idx.floor("D").unique()
    probs = np.full((len(idx), n_states), np.nan)
    trans = []
    for d in days:
        test = (idx.floor("D") == d)
        train = (idx < d) & (idx >= d - pd.Timedelta(days=train_days))
        if train.sum() < min_train_days * 96:
            continue
        Xtr = X_all[train]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Z_tr = (Xtr - mu) / sd
        best, best_ll = None, -np.inf
        for seed in (1, 2, 3):                       # EM is local; take the best of 3
            m = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=60,
                            random_state=seed, min_covar=1e-3)
            try:
                m.fit(Z_tr)
                ll = m.score(Z_tr)
            except Exception:
                continue
            if ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            continue
        # Order states by the mean of standardized log-RV: 0 = calmest.
        order = np.argsort(best.means_[:, 1])
        # Filter forward over train + test so the state at the start of the test
        # day carries the history; keep only the test-day part.
        span = train | test
        p = _forward_filter(best, (X_all[span] - mu) / sd)[:, order]
        probs[test] = p[-test.sum():]
        trans.append(best.transmat_[np.ix_(order, order)])
    out = pd.DataFrame(probs, index=idx, columns=[f"hmm_p{i}" for i in range(n_states)])
    out["hmm_state"] = np.where(out.isna().any(axis=1), -1, np.nanargmax(np.nan_to_num(probs, nan=-1), axis=1))
    return out, (np.mean(trans, axis=0) if trans else None)


# --------------------------------------------------------------- BOCPD
def bocpd(x: np.ndarray, hazard_lambda: float = 96.0, r_max: int = 400,
          mu0: float = 0.0, kappa0: float = 1.0, alpha0: float = 1.0, beta0: float = 1.0):
    """Adams & MacKay online change-point detection, Normal-Inverse-Gamma prior.

    Returns P(r_t = 0 | x_1..x_t) and E[r_t | x_1..x_t]. Run length truncated
    at r_max for O(T * r_max) cost. x should be roughly standardized.
    """
    T = len(x)
    H = 1.0 / hazard_lambda
    logR = np.array([0.0])
    mu = np.array([mu0]); kappa = np.array([kappa0])
    alpha = np.array([alpha0]); beta = np.array([beta0])
    cp = np.zeros(T); erl = np.zeros(T)
    for t in range(T):
        # Student-t predictive for each current run length
        nu = 2 * alpha
        scale2 = beta * (kappa + 1) / (alpha * kappa)
        z = (x[t] - mu) ** 2 / scale2
        logpred = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * scale2)
                   - (nu + 1) / 2 * np.log1p(z / nu))
        grow = logR + logpred + np.log(1 - H)
        chg = logsumexp(logR + logpred + np.log(H))
        logR = np.concatenate([[chg], grow])
        logR -= logsumexp(logR)
        # posterior parameter updates (new run gets the prior)
        mu_n = (kappa * mu + x[t]) / (kappa + 1)
        beta_n = beta + kappa * (x[t] - mu) ** 2 / (2 * (kappa + 1))
        mu = np.concatenate([[mu0], mu_n]); kappa = np.concatenate([[kappa0], kappa + 1])
        alpha = np.concatenate([[alpha0], alpha + 0.5]); beta = np.concatenate([[beta0], beta_n])
        if len(logR) > r_max:
            logR, mu, kappa, alpha, beta = (a[:r_max] for a in (logR, mu, kappa, alpha, beta))
            logR -= logsumexp(logR)
        p = np.exp(logR)
        cp[t] = p[0]
        erl[t] = (p * np.arange(len(p))).sum()
    return cp, erl


# ----------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2: regimes")
    ap.add_argument("--hmm-states", type=int, default=3)
    args = ap.parse_args(argv)

    REG_DIR.mkdir(parents=True, exist_ok=True)
    syms = sorted(p.stem for p in FEAT_DIR.glob("*.parquet"))
    if not syms:
        raise SystemExit("No phase1 features. Run phase1_features.py first.")

    mf = pd.read_parquet(FEAT_DIR / f"{C.MARKET_SYMBOL}.parquet",
                         columns=["close", "trend_t120", "mkt_breadth60"])
    with timed(log, "HMM walk-forward (daily refit, forward-filtered)"):
        b15 = btc_15m(mf)
        hmm, A = hmm_walkforward(b15, n_states=args.hmm_states)
    with timed(log, "BOCPD"):
        z = (b15["r"] - b15["r"].rolling(96 * 7, min_periods=96).mean()) / \
            (b15["r"].rolling(96 * 7, min_periods=96).std() + 1e-12)
        cp, erl = bocpd(z.fillna(0).clip(-8, 8).values)
        hmm["cp_prob"] = cp
        hmm["run_length"] = erl

    # 15-min values are keyed by the last 1m row of their group -> ffill onto 1m.
    mkt = hmm.reindex(mf.index).ffill()
    mkt["hmm_state"] = mkt["hmm_state"].fillna(-1).astype(np.int8)
    bt, br = mf["trend_t120"].astype(float), mf["mkt_breadth60"].astype(float)
    mkt["mkt_bias"] = np.where((bt > 2) & (br > 0.6), 2, np.where((bt < -2) & (br < 0.4), 0, 1)).astype(np.int8)
    for c in mkt.columns:
        if mkt[c].dtype == np.float64:
            mkt[c] = mkt[c].astype(np.float32)
    save_parquet(mkt, OUT / "market_regime.parquet")
    if A is not None:
        pd.DataFrame(A, index=[HMM_NAMES[i] for i in range(len(A))],
                     columns=[HMM_NAMES[i] for i in range(len(A))]).round(4).to_csv(OUT / "hmm_transition.csv")

    rows = []
    with timed(log, f"symbol regimes for {len(syms)} symbols"):
        for s in syms:
            f = pd.read_parquet(FEAT_DIR / f"{s}.parquet",
                                columns=["rv240", "trend_t120", "er120", "session", "tradeable", "r15"])
            r = symbol_regimes(f)
            r = r.join(mkt[["hmm_state", "hmm_p0", "hmm_p1", "hmm_p2", "cp_prob", "run_length", "mkt_bias"]])
            save_parquet(r, REG_DIR / f"{s}.parquet")

            # Descriptive only: forward 15m |return| by regime on tradeable minutes.
            fwd = f["r15"].shift(-15).astype(float)
            m = f["tradeable"].astype(bool)
            for (tr, vo), grp in r[m].groupby(["trend_regime", "vol_regime"]):
                fr = fwd.loc[grp.index].dropna()
                if len(fr) < 500:
                    continue
                rows.append(dict(symbol=s, trend=TREND_NAMES[tr], vol=VOL_NAMES[vo], minutes=len(grp),
                                 share=len(grp) / m.sum(),
                                 fwd15_mean_bp=1e4 * fr.mean(), fwd15_abs_bp=1e4 * fr.abs().mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "regime_summary.csv", index=False)

    # Market-level report
    valid = mkt["hmm_state"] >= 0
    occ = mkt.loc[valid, "hmm_state"].value_counts(normalize=True).sort_index()
    st = mkt.loc[valid, "hmm_state"].values
    runs = np.diff(np.flatnonzero(np.r_[True, st[1:] != st[:-1], True]))
    log.info("HMM state occupancy (filtered): %s",
             {HMM_NAMES[int(k)]: round(float(v), 3) for k, v in occ.items()})
    log.info("HMM median state duration: %.0f min | BOCPD mean P(change): %.4f",
             np.median(runs), float(np.nanmean(cp)))
    if A is not None:
        log.info("Avg transition matrix (calm/normal/turbulent):\n%s", np.round(A, 3))
    agg = summ.groupby(["trend", "vol"]).agg(share=("share", "mean"),
                                              fwd15_abs_bp=("fwd15_abs_bp", "median")).round(3)
    log.info("Per-symbol regime cells (mean share, median |fwd15| bp):\n%s", agg.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
