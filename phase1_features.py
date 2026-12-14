#!/usr/bin/env python3
"""
PHASE 1 - Data cleaning and feature engineering
================================================

    python phase1_features.py                 # all symbols in data/ohlcv_1m
    python phase1_features.py --symbols BTCUSD,ETHUSD,SOLUSD

Output -> phase1_features/
    features/<SYMBOL>.parquet   one row per minute, every feature trailing-only
    summary.csv                 per-symbol tradeable share, liquidity, staleness
    feature_list.json           the model feature columns, consumed by phase 4

Principles
----------
1. Every feature at minute t uses bars <= t only. A signal computed on bar t's
   close is executed at bar t+1's open (enforced in phase 3), so nothing here
   may peek forward. `verify_no_lookahead()` checks this mechanically.
2. Missing minutes are re-inserted as flat, zero-volume bars and flagged. The QC
   showed a median 80% zero-volume share: staleness is information, not noise,
   and it is kept as a feature instead of being silently forward-filled away.
3. `tradeable` is decided per minute from trailing liquidity and staleness. No
   symbol is dropped globally, so the universe carries no look-ahead.

Mathematics used
----------------
* log-returns and their aggregation (additivity of log returns)
* realised variance, Parkinson range estimator, semivariances (RS+/RS-)
* sample skewness / excess kurtosis of the return distribution (the "skew")
* rolling OLS slope and its t-statistic (closed-form, O(n))
* Kaufman efficiency ratio; Lo-MacKinlay variance ratio VR(5)
* rolling beta = Cov(r_i, r_m)/Var(r_m) and the beta-hedged residual
* AR(1) fit of the residual -> Ornstein-Uhlenbeck mean-reversion half-life
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

import config as C
from common import (contract_values, get_logger, list_symbols, read_ohlcv,
                    save_json, save_parquet, session_code, timed)

OUT = C.P1_DIR
FEAT_DIR = OUT / "features"
log = get_logger("phase1", OUT / "phase1.log")

EPS = 1e-12


# ----------------------------------------------------------------- helpers
def _roll(s: pd.Series, n: int, minp: float = 0.5):
    return s.rolling(n, min_periods=max(2, int(n * minp)))


def rolling_ols_t(y: pd.Series, n: int) -> tuple:
    """Slope (per bar) and t-stat of y on time over a trailing window of n bars.

    Closed form with rolling moments: slope = Cov(t,y)/Var(t). Var(t) of n
    consecutive integers is (n^2-1)/12, so only E[y], E[ty], E[y^2] roll.
    """
    t = pd.Series(np.arange(len(y), dtype=np.float64), index=y.index)
    yv = y.astype(np.float64)
    m_y = yv.rolling(n, min_periods=n).mean()
    m_t = t.rolling(n, min_periods=n).mean()
    m_ty = (t * yv).rolling(n, min_periods=n).mean()
    m_yy = (yv * yv).rolling(n, min_periods=n).mean()
    var_t = (n * n - 1) / 12.0
    cov = m_ty - m_t * m_y
    slope = cov / var_t
    var_y = (m_yy - m_y * m_y).clip(lower=0)
    rss = (n * (var_y - slope * slope * var_t)).clip(lower=0)
    sigma2 = rss / max(n - 2, 1)
    se = np.sqrt(sigma2 / (n * var_t))
    tstat = slope / (se + EPS)
    # A perfectly flat (stale) window has no information: t-stat -> 0, not inf.
    tstat = tstat.where(var_y > 1e-14, 0.0).clip(-50, 50)
    return slope, tstat


def rolling_beta(ri: pd.Series, rm: pd.Series, n: int) -> pd.Series:
    mi = ri.rolling(n, min_periods=n // 2).mean()
    mm = rm.rolling(n, min_periods=n // 2).mean()
    cov = (ri * rm).rolling(n, min_periods=n // 2).mean() - mi * mm
    var = (rm * rm).rolling(n, min_periods=n // 2).mean() - mm * mm
    return (cov / (var + EPS)).clip(-3, 5)


def rolling_ar1(x: pd.Series, n: int) -> pd.Series:
    """phi of x_t = a + phi x_{t-1} + e over a trailing window (OLS)."""
    x0 = x.shift(1)
    m1 = x.rolling(n, min_periods=n // 2).mean()
    m0 = x0.rolling(n, min_periods=n // 2).mean()
    cov = (x * x0).rolling(n, min_periods=n // 2).mean() - m1 * m0
    var = (x0 * x0).rolling(n, min_periods=n // 2).mean() - m0 * m0
    return (cov / (var + EPS)).clip(-0.999, 0.9999)


# ------------------------------------------------------------ per symbol
def clean_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Re-insert missing minutes as flat zero-volume bars and flag them."""
    full = pd.date_range(df.index[0], df.index[-1], freq="1min", tz="UTC")
    out = df.reindex(full)
    out["is_filled"] = out["close"].isna().astype(np.int8)
    out["close"] = out["close"].ffill()
    for c in ("open", "high", "low"):
        out[c] = out[c].fillna(out["close"])
    out["volume"] = out["volume"].fillna(0.0)
    return out


def base_features(sym: str, df: pd.DataFrame, cv: float) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    o, h, l, c, v = (df[k].astype(np.float64) for k in ("open", "high", "low", "close", "volume"))

    f["open"], f["high"], f["low"], f["close"], f["volume"] = o, h, l, c, v
    f["is_filled"] = df["is_filled"]
    f["notional"] = v * c * cv                     # USD traded in the bar
    f["is_active"] = (v > 0).astype(np.int8)

    lr = np.log(c)
    r1 = lr.diff()
    f["r1"] = r1
    for k in (3, 5, 15, 30, 60, 240):
        f[f"r{k}"] = lr - lr.shift(k)
    f["ret_24h"] = c / c.shift(C.BARS_PER_DAY) - 1.0        # the friend's leaderboard metric

    # ---- volatility (the unit every barrier is measured in)
    # sigma_15: std of overlapping 15-min log returns, trailing 12h. Measured
    # at the 15-min horizon directly, so the stale-price bias of 1m returns
    # (variance ratio < 1 on illiquid names) does not leak into the barriers.
    f["sigma15"] = _roll(f["r15"], 720, 0.33).std()
    f["rv60"] = np.sqrt(_roll(r1 * r1, 60).sum())
    f["rv240"] = np.sqrt(_roll(r1 * r1, 240).sum())
    hl2 = np.log(h / l) ** 2
    f["parkinson60"] = np.sqrt(_roll(hl2, 60).mean() / (4 * np.log(2)))
    f["vol_ratio"] = f["rv60"] / (f["rv240"] / 2.0 + EPS)   # sqrt(240/60)=2

    # ---- distribution shape: the "skew" family
    f["skew60"] = _roll(r1, 60).skew()
    f["skew240"] = _roll(r1, 240).skew()
    f["kurt240"] = _roll(r1, 240).kurt()
    up = (r1.clip(lower=0) ** 2)
    dn = (r1.clip(upper=0) ** 2)
    rs_up, rs_dn = _roll(up, 240).sum(), _roll(dn, 240).sum()
    f["rs_asym240"] = (rs_up - rs_dn) / (rs_up + rs_dn + EPS)   # signed jump variation
    rs_up60, rs_dn60 = _roll(up, 60).sum(), _roll(dn, 60).sum()
    f["rs_asym60"] = (rs_up60 - rs_dn60) / (rs_up60 + rs_dn60 + EPS)

    # ---- VWAP / Bollinger / range location, in sigma units
    tp = (h + l + c) / 3.0
    sig_px = f["sigma15"] * c + EPS
    for n in (60, 240):
        pv = _roll(tp * v, n).sum()
        vv = _roll(v, n).sum()
        vwap = (pv / vv.replace(0, np.nan)).fillna(c)
        f[f"vwap_z{n}"] = (c - vwap) / sig_px
    day = df.index.floor("D")
    cum_pv = (tp * v).groupby(day).cumsum()
    cum_v = v.groupby(day).cumsum()
    f["vwap_day_z"] = (c - (cum_pv / cum_v.replace(0, np.nan)).fillna(c)) / sig_px
    for n in (20, 60):
        m = _roll(c, n).mean()
        s = _roll(c, n).std()
        f[f"bb_z{n}"] = ((c - m) / (s + EPS)).clip(-10, 10)
    for n in (60, 1440):
        hi = _roll(h, n, 0.25).max()
        lo = _roll(l, n, 0.25).min()
        f[f"range_pos{n}"] = ((c - lo) / (hi - lo + EPS)).clip(0, 1)
    hi24 = _roll(h, C.BARS_PER_DAY, 0.25).max()
    lo24 = _roll(l, C.BARS_PER_DAY, 0.25).min()
    f["dist_24h_high"] = (lr - np.log(hi24)) / (f["sigma15"] + EPS)
    f["dist_24h_low"] = (lr - np.log(lo24)) / (f["sigma15"] + EPS)

    # ---- trend: OLS t-stat, efficiency ratio, variance ratio
    for n in (30, 120):
        _, t = rolling_ols_t(lr, n)
        f[f"trend_t{n}"] = t
        f[f"er{n}"] = (lr - lr.shift(n)).abs() / (_roll(r1.abs(), n).sum() + EPS)
    var1 = _roll(r1, 240).var()
    var5 = _roll(f["r5"], 240).var()
    f["vr5"] = (var5 / (5 * var1 + EPS)).clip(0, 5)          # <1 reverting, >1 trending

    # ---- activity / liquidity
    n15 = _roll(f["notional"], 15).sum()
    ln15 = np.log1p(n15)
    f["vol_z15"] = (ln15 - _roll(ln15, 1440, 0.25).mean()) / (_roll(ln15, 1440, 0.25).std() + EPS)
    f["stale60"] = 1.0 - _roll(f["is_active"].astype(float), 60).mean()
    f["stale1440"] = 1.0 - _roll(f["is_active"].astype(float), 1440, 0.25).mean()
    f["adv_24h_usd"] = _roll(f["notional"], 1440, 0.25).sum()
    f["avg_1m_notional"] = f["adv_24h_usd"] / 1440.0
    f["bars_since_start"] = np.arange(len(f), dtype=np.int64)

    # ---- calendar
    mod = df.index.hour * 60 + df.index.minute
    f["tod_sin"] = np.sin(2 * np.pi * mod / 1440.0)
    f["tod_cos"] = np.cos(2 * np.pi * mod / 1440.0)
    f["dow"] = df.index.dayofweek.astype(np.int8)
    f["session"] = session_code(df.index)
    fi = C.FUNDING_INTERVAL_HOURS * 60
    f["min_to_funding"] = (fi - (mod % fi)).astype(np.int16)

    f["tradeable"] = (
        (f["adv_24h_usd"] >= C.UNIVERSE.min_adv_usd_24h)
        & (f["stale1440"] <= C.UNIVERSE.max_stale_frac_24h)
        & (f["bars_since_start"] >= C.UNIVERSE.min_history_bars)
        & f["sigma15"].notna()
    ).astype(np.int8)
    return f


def add_market_relative(f: pd.DataFrame, mkt: pd.DataFrame) -> pd.DataFrame:
    """Beta to BTC, beta-hedged residual, OU half-life, market state columns."""
    m = mkt.reindex(f.index)
    # Beta on 5-min returns: less stale-price attenuation than on 1-min.
    beta = rolling_beta(f["r5"], m["r5"], 1440)
    f["beta_btc"] = beta
    b = beta.shift(1)                                  # use yesterday-to-now beta, lagged
    for k in (15, 60):
        f[f"resid{k}"] = f[f"r{k}"] - b * m[f"r{k}"]
    # Residual "price": cumulative beta-hedged log return. Its z-score and AR(1)
    # phi give an Ornstein-Uhlenbeck reading: dX = kappa(mu - X)dt + s dW,
    # phi = exp(-kappa), half-life = ln2/kappa (in minutes).
    spread = (f["r1"].fillna(0) - b.fillna(1.0) * m["r1"].fillna(0)).cumsum()
    mu = _roll(spread, 240).mean()
    sd = _roll(spread, 240).std()
    f["ou_z"] = ((spread - mu) / (sd + EPS)).clip(-10, 10)
    phi = rolling_ar1(spread, 240)
    kappa = -np.log(phi.clip(1e-6, 0.9999))
    f["ou_halflife"] = (np.log(2) / (kappa + EPS)).clip(0, 10_000)

    for col in ("r15", "r60", "rv60", "trend_t120", "vol_z15"):
        f[f"btc_{col}"] = m[col]
    return f


# --------------------------------------------------------- cross section
XS_COLS = ["ret_24h", "r60", "r15", "vol_z15", "skew60"]


def cross_sectional(panels: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Percentile ranks among symbols that are tradeable at that minute."""
    tradeable = pd.DataFrame({s: p["tradeable"] for s, p in panels.items()}).astype(bool)
    out = {s: pd.DataFrame(index=panels[s].index) for s in panels}
    n_tr = tradeable.sum(axis=1)
    for col in XS_COLS:
        wide = pd.DataFrame({s: p[col] for s, p in panels.items()}).where(tradeable)
        rk = wide.rank(axis=1, pct=True)
        for s in panels:
            out[s][f"xs_rank_{col}"] = rk[s].reindex(out[s].index)
        if col == "r60":
            breadth = (wide > 0).sum(axis=1) / n_tr.replace(0, np.nan)
            disp = wide.std(axis=1)
            for s in panels:
                out[s]["mkt_breadth60"] = breadth.reindex(out[s].index)
                out[s]["xs_disp60"] = disp.reindex(out[s].index)
    for s in panels:
        out[s]["n_tradeable"] = n_tr.reindex(out[s].index)
    return out


# The columns the ML models see. Raw prices/volumes are excluded (non-stationary).
MODEL_FEATURES: List[str] = [
    "r1", "r3", "r5", "r15", "r30", "r60", "r240", "ret_24h",
    "sigma15", "rv60", "rv240", "parkinson60", "vol_ratio",
    "skew60", "skew240", "kurt240", "rs_asym60", "rs_asym240",
    "vwap_z60", "vwap_z240", "vwap_day_z", "bb_z20", "bb_z60",
    "range_pos60", "range_pos1440", "dist_24h_high", "dist_24h_low",
    "trend_t30", "trend_t120", "er30", "er120", "vr5",
    "vol_z15", "stale60", "stale1440",
    "tod_sin", "tod_cos", "dow", "session", "min_to_funding",
    "beta_btc", "resid15", "resid60", "ou_z", "ou_halflife",
    "btc_r15", "btc_r60", "btc_rv60", "btc_trend_t120", "btc_vol_z15",
    "xs_rank_ret_24h", "xs_rank_r60", "xs_rank_r15", "xs_rank_vol_z15", "xs_rank_skew60",
    "mkt_breadth60", "xs_disp60", "n_tradeable",
]

# Compact per-bar channels for the LSTM/GRU sequence input (stationary, scaled).
SEQ_FEATURES: List[str] = ["r1", "vwap_z60", "bb_z20", "vol_z15", "stale60",
                           "range_pos60", "resid15", "btc_r15"]


def verify_no_lookahead(sym: str, df_raw: pd.DataFrame, cv: float,
                        mraw: pd.DataFrame, mcv: float, cut_frac: float = 0.6) -> None:
    """Recompute features on data truncated at T; values at T must not change.

    If any feature at time T depended on bars after T, truncating the input
    would change it. Both the symbol AND the market series are truncated, so
    a leak in the BTC features would be caught too. Mechanical, not a review.
    """
    g = clean_grid(df_raw)
    T = g.index[int(len(g) * cut_frac)]
    mg = clean_grid(mraw)
    m_full = base_features(C.MARKET_SYMBOL, mg, mcv)
    m_trunc = base_features(C.MARKET_SYMBOL, mg.loc[:T], mcv)
    full = add_market_relative(base_features(sym, g, cv), m_full)
    trunc = add_market_relative(base_features(sym, g.loc[:T], cv), m_trunc)
    cols = [c for c in MODEL_FEATURES if c in full.columns and c in trunc.columns]
    a = full.loc[T, cols].astype(float)
    b = trunc.loc[T, cols].astype(float)
    diff = (a - b).abs()
    bad = diff[(diff > 1e-6 * (1 + a.abs())) & ~(a.isna() & b.isna())]
    if len(bad):
        raise AssertionError(f"LOOK-AHEAD in {sym}: {bad.to_dict()}")
    log.info("look-ahead check passed for %s at %s (%d features)", sym, T, len(cols))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 1: features")
    ap.add_argument("--symbols", default=None)
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args(argv)

    symbols = args.symbols.split(",") if args.symbols else list_symbols()
    if C.MARKET_SYMBOL not in symbols:
        symbols = [C.MARKET_SYMBOL] + symbols
    cvs = contract_values()
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    with timed(log, "market series"):
        mraw = read_ohlcv(C.MARKET_SYMBOL)
        mkt = base_features(C.MARKET_SYMBOL, clean_grid(mraw), cvs[C.MARKET_SYMBOL])

    if not args.skip_check:
        chk = "ETHUSD" if "ETHUSD" in symbols else symbols[-1]
        verify_no_lookahead(chk, read_ohlcv(chk), cvs.get(chk, 1.0),
                            mraw, cvs[C.MARKET_SYMBOL])

    # Pass 1: per-symbol features straight to disk (float32). Only the few
    # columns the cross-section needs stay in memory - 76 symbols x 130k
    # minutes x 75 float64 columns would be ~6 GB otherwise.
    slim: Dict[str, pd.DataFrame] = {}
    with timed(log, f"base features for {len(symbols)} symbols"):
        for s in symbols:
            if s not in cvs:
                log.warning("%s missing from universe.csv; skipped", s)
                continue
            g = clean_grid(read_ohlcv(s))
            f = add_market_relative(base_features(s, g, cvs[s]), mkt)
            num = f.select_dtypes(include=["float64"]).columns
            f[num] = f[num].astype(np.float32)
            save_parquet(f, FEAT_DIR / f"{s}.parquet")
            slim[s] = f[XS_COLS + ["tradeable"]].copy()
            del f

    with timed(log, "cross-sectional ranks"):
        xs = cross_sectional(slim)
    del slim

    # Pass 2: attach the cross-sectional columns.
    rows = []
    for s in xs:
        f = pd.read_parquet(FEAT_DIR / f"{s}.parquet").join(xs[s].astype(np.float32))
        save_parquet(f, FEAT_DIR / f"{s}.parquet")
        rows.append(dict(symbol=s, bars=len(f), first=f.index[0], last=f.index[-1],
                         tradeable_pct=round(100 * f["tradeable"].mean(), 2),
                         median_adv_usd=float(f["adv_24h_usd"].median()),
                         median_stale=float(f["stale1440"].median()),
                         median_sigma15_bp=float(1e4 * f["sigma15"].median())))
    summ = pd.DataFrame(rows).sort_values("tradeable_pct", ascending=False)
    summ.to_csv(OUT / "summary.csv", index=False)
    save_json({"model_features": MODEL_FEATURES, "seq_features": SEQ_FEATURES},
              OUT / "feature_list.json")

    ever = summ[summ.tradeable_pct > 0]
    log.info("%d symbols written; %d are tradeable at least some of the time; "
             "%d tradeable >50%% of minutes", len(summ), len(ever),
             int((summ.tradeable_pct > 50).sum()))
    log.info("Top by tradeable share:\n%s",
             summ.head(25)[["symbol", "tradeable_pct", "median_adv_usd",
                            "median_stale", "median_sigma15_bp"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
