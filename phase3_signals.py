#!/usr/bin/env python3
"""
PHASE 3 - Strategy library and triple-barrier labelling
=======================================================

    python phase3_signals.py                  # maker-entry execution (default)
    python phase3_signals.py --mode taker     # worst case: market in, market out

Input : phase1_features/features, phase2_regimes/regimes
Output -> phase3_signals/
    events.parquet                 every candidate trade, its path outcome, net P&L
    baseline_by_strategy.csv       primary-signal stats BEFORE any ML filter
    baseline_by_strategy_regime.csv
    baseline_by_strategy_session.csv
    null_benchmark.csv             random entries with identical barriers

The seven primary strategies (each fires only in the conditions it is built for)
----------------------------------------------------------------------------------
  xs_fade_gainers   Your friend's method, made systematic: among symbols tradeable
                    right now, short the top-quintile 24h gainers only when the
                    move is locally overextended (stretched above 1h VWAP, at the
                    top of the 1h range). Fading strength without an exhaustion
                    trigger is how shorts get squeezed at 10x.
  xs_bounce_losers  The mirror: long bottom-quintile 24h losers on capitulation.
  vwap_reversion    Range regime + variance ratio < 1 (the series is locally
                    mean-reverting) + price > 2 sigma from 1h VWAP -> fade.
  ou_residual       Beta-hedged residual vs BTC modelled as an Ornstein-Uhlenbeck
                    process; trade |z| > 2 when the fitted half-life is 3-60 min.
  skew_reversal     "Trade the skew": realised 1h skewness > 2 with upside
                    semivariance dominating = a pump -> fade (mirror for dumps).
  trend_breakout    Trend regime (efficiency ratio > 2x its random-walk null) +
                    break of the 60-min range with a volume surge -> go with it.
                    This is the longer-hold bucket (up to 90 min).
  session_orb       Time-of-day: 15-minute opening-range breakout at the Asia,
                    Europe and US session opens.

Execution / labelling realism
-----------------------------
* Signal on bar t's close; nothing executes before bar t+1.
* maker_entry: a post-only limit rests MAKER_ENTRY_OFFSET_BP inside the signal
  price for MAKER_ENTRY_TTL_MIN bars. It fills only if a later bar trades
  THROUGH it by maker_through_bp with non-zero volume. Unfilled = no trade.
  Filled trades are adversely selected (price came to you); that is the
  honest version and the ML in phase 4 learns from exactly this population.
* Take-profit is a resting maker limit (needs trade-through). Stop-loss and
  the time barrier are taker, with slippage; a bar that gaps through the stop
  fills at the open, not at the stop.
* TP and SL touched in the same bar -> the STOP is assumed first.
* On the entry bar itself only the stop is checked (the order of intrabar
  events is unknown, so the pessimistic assumption is taken).
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable, Dict

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

import config as C
from common import SESSION_NAMES, get_logger, notional_usd_per_trade, save_parquet, taker_slippage_bp, timed

OUT = C.P3_DIR
FEAT_DIR = C.P1_DIR / "features"
REG_DIR = C.P2_DIR / "regimes"
log = get_logger("phase3", OUT / "phase3.log")

TREND_NAMES = {0: "down", 1: "range", 2: "up"}
VOL_NAMES = {0: "lowvol", 1: "midvol", 2: "highvol"}

SIG_COLS = ["open", "high", "low", "close", "volume", "is_active", "tradeable", "sigma15",
            "adv_24h_usd", "avg_1m_notional", "ret_24h", "r15", "vwap_z60", "bb_z20",
            "range_pos60", "vr5", "vol_z15", "skew60", "rs_asym60", "ou_z", "ou_halflife",
            "beta_btc", "xs_rank_ret_24h", "n_tradeable", "session"]


# --------------------------------------------------------------- strategies
# Each returns side in {-1, 0, +1} per minute. 0 = no signal.
def s_fade_gainers(f, r):
    cond = ((f.xs_rank_ret_24h >= 0.8) & (f.ret_24h > 0.03) & (f.n_tradeable >= 4)
            & (f.vwap_z60 > 1.5) & (f.range_pos60 > 0.85))
    return np.where(cond, -1, 0)


def s_bounce_losers(f, r):
    cond = ((f.xs_rank_ret_24h <= 0.2) & (f.ret_24h < -0.03) & (f.n_tradeable >= 4)
            & (f.vwap_z60 < -1.5) & (f.range_pos60 < 0.15))
    return np.where(cond, 1, 0)


def s_vwap_reversion(f, r):
    base = (r.trend_regime == 1) & (f.vr5 < 1.0) & (f.bb_z20.abs() > 2.0)
    return np.where(base & (f.vwap_z60 > 2.0), -1, np.where(base & (f.vwap_z60 < -2.0), 1, 0))


def s_ou_residual(f, r):
    base = ((f.ou_halflife >= 3) & (f.ou_halflife <= 60) & (f.beta_btc > 0.3))
    return np.where(base & (f.ou_z > 2.0), -1, np.where(base & (f.ou_z < -2.0), 1, 0))


def s_skew_reversal(f, r):
    pump = (f.skew60 > 2.0) & (f.rs_asym60 > 0.4) & (f.r15 > 0)
    dump = (f.skew60 < -2.0) & (f.rs_asym60 < -0.4) & (f.r15 < 0)
    return np.where(pump, -1, np.where(dump, 1, 0))


def s_trend_breakout(f, r):
    up = (r.trend_regime == 2) & (f.range_pos60 >= 0.98) & (f.vol_z15 > 1.0)
    dn = (r.trend_regime == 0) & (f.range_pos60 <= 0.02) & (f.vol_z15 > 1.0)
    return np.where(up, 1, np.where(dn, -1, 0))


def s_session_orb(f, r):
    """15-min opening-range breakout, valid 15-75 min after a session opens."""
    idx = f.index
    sess_start_hours = {0, 7, 13}                       # asia, europe, us opens (UTC)
    # minutes since the most recent session open (only within the open hour + 1h)
    mins = (idx.hour * 60 + idx.minute).values
    opens = np.array(sorted(sess_start_hours)) * 60
    since = np.full(len(idx), 10_000)
    for o in opens:
        d = mins - o
        since = np.where((d >= 0) & (d < since), d, since)
    # Integer day number, independent of the index's datetime resolution
    # (pandas 3 may store s / us / ns; raw int64 arithmetic on it is unit-dependent).
    day_num = np.asarray((idx.floor("D") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(days=1))
    sess_id = day_num * 1440 + (mins - since)                         # unique per session open
    in_or = since < 15
    g = pd.Series(sess_id, index=idx)
    or_hi = f["high"].where(in_or).groupby(g).transform("max")
    or_lo = f["low"].where(in_or).groupby(g).transform("min")
    window = (since >= 15) & (since < 75)
    up = window & (f.close > or_hi) & (f.vol_z15 > 0.5)
    dn = window & (f.close < or_lo) & (f.vol_z15 > 0.5)
    return np.where(up, 1, np.where(dn, -1, 0))


STRATEGIES: Dict[str, Callable] = {
    "xs_fade_gainers": s_fade_gainers,
    "xs_bounce_losers": s_bounce_losers,
    "vwap_reversion": s_vwap_reversion,
    "ou_residual": s_ou_residual,
    "skew_reversal": s_skew_reversal,
    "trend_breakout": s_trend_breakout,
    "session_orb": s_session_orb,
}


def apply_cooldown(pos: np.ndarray, cooldown: int) -> np.ndarray:
    keep, last = [], -10**9
    for p in pos:
        if p - last >= cooldown:
            keep.append(p)
            last = p
    return np.asarray(keep, dtype=np.int64)


# ---------------------------------------------------------------- labelling
def label(arr: Dict[str, np.ndarray], pos: np.ndarray, side: np.ndarray,
          bar: C.Barrier, mode: str, ref_notional: float) -> pd.DataFrame:
    """Vectorised triple-barrier outcome for events at bar positions `pos`."""
    N = len(arr["close"])
    TTL = C.MAKER_ENTRY_TTL_MIN if mode == "maker_entry" else 1
    H = bar.max_hold_min
    W = TTL + H + 1
    ok = pos + 1 + W <= N
    pos, side = pos[ok], side[ok]
    if len(pos) == 0:
        return pd.DataFrame()
    th = C.COSTS.maker_through_bp / 1e4
    o = swv(arr["open"], W)[pos + 1]
    h = swv(arr["high"], W)[pos + 1]
    l = swv(arr["low"], W)[pos + 1]
    c = swv(arr["close"], W)[pos + 1]
    v = swv(arr["volume"], W)[pos + 1]
    P = arr["close"][pos]
    sig = arr["sigma15"][pos]
    adv = arr["adv_24h_usd"][pos]
    avg1m = arr["avg_1m_notional"][pos]
    slip = taker_slippage_bp(np.full(len(pos), ref_notional), adv, avg1m) / 1e4
    n = len(pos)
    rows = np.arange(n)

    # ---- entry
    if mode == "maker_entry":
        L = P * (1 - side * C.MAKER_ENTRY_OFFSET_BP / 1e4)
        through = np.where(side[:, None] > 0, l[:, :TTL] <= (L * (1 - th))[:, None],
                           h[:, :TTL] >= (L * (1 + th))[:, None]) & (v[:, :TTL] > 0)
        filled = through.any(1)
        fbar = np.where(filled, through.argmax(1), -1)
        E = L.copy()
        entry_maker = np.ones(n, dtype=bool)
    else:
        filled = v[:, 0] >= 0          # market order always fills
        fbar = np.zeros(n, dtype=np.int64)
        E = o[:, 0] * (1 + side * slip)
        entry_maker = np.zeros(n, dtype=bool)

    tp = np.maximum(bar.tp_sigma * sig, bar.min_tp_bp / 1e4)
    sl = np.minimum(bar.sl_sigma * sig, bar.max_sl_bp / 1e4)
    tp_px = E * (1 + side * tp)
    sl_px = E * (1 - side * sl)

    fb = np.clip(fbar, 0, None)
    # stop on the fill bar itself (pessimistic)
    sl_on_fill = np.where(side > 0, l[rows, fb] <= sl_px, h[rows, fb] >= sl_px) & filled

    cols = fb[:, None] + 1 + np.arange(H)[None, :]
    hh, ll, oo, cc = h[rows[:, None], cols], l[rows[:, None], cols], o[rows[:, None], cols], c[rows[:, None], cols]
    tp_hit = np.where(side[:, None] > 0, hh >= (tp_px * (1 + th))[:, None], ll <= (tp_px * (1 - th))[:, None])
    sl_hit = np.where(side[:, None] > 0, ll <= sl_px[:, None], hh >= sl_px[:, None])
    BIG = H + 10
    i_tp = np.where(tp_hit.any(1), tp_hit.argmax(1), BIG)
    i_sl = np.where(sl_hit.any(1), sl_hit.argmax(1), BIG)

    exit_type = np.where(sl_on_fill, "sl", np.where(i_sl <= i_tp, np.where(i_sl < BIG, "sl", "time"), "tp"))
    k = np.where(exit_type == "tp", i_tp, np.where(exit_type == "sl", i_sl, H - 1))
    k = np.where(sl_on_fill, -1, k)
    kk = np.clip(k, 0, H - 1)
    # exit price
    gap_open = oo[rows, kk]
    sl_fill = np.where(side > 0, np.minimum(sl_px, gap_open), np.maximum(sl_px, gap_open))
    sl_fill = np.where(sl_on_fill, sl_px, sl_fill)
    X = np.where(exit_type == "tp", tp_px,
                 np.where(exit_type == "sl", sl_fill, cc[rows, kk]))
    exit_taker = exit_type != "tp"
    X = np.where(exit_taker, X * (1 - side * slip), X)

    gross = side * (X - E) / E
    fee = C.COSTS.fee_rate(True) * entry_maker + C.COSTS.fee_rate(False) * (~entry_maker)
    fee = fee + np.where(exit_taker, C.COSTS.fee_rate(False), C.COSTS.fee_rate(True))
    net = gross - fee

    # Path extremes while the position was open (for the liquidation check in
    # phase 5). Bars BEFORE the exit bar count in full. On a stop-loss exit bar
    # the stop has already filled on the way through, so the adverse extreme of
    # that bar is capped at the exit price; counting the whole bar would flag
    # liquidations the stop itself prevented.
    cm_hi = np.maximum.accumulate(hh, axis=1)
    cm_lo = np.minimum.accumulate(ll, axis=1)
    prev = np.maximum(kk - 1, 0)
    has_prev = kk > 0
    pre_hi = np.where(has_prev, cm_hi[rows, prev], E)
    pre_lo = np.where(has_prev, cm_lo[rows, prev], E)
    is_sl = exit_type == "sl"
    bar_hi = np.where(is_sl & (side < 0), np.minimum(hh[rows, kk], X), hh[rows, kk])
    bar_lo = np.where(is_sl & (side > 0), np.maximum(ll[rows, kk], X), ll[rows, kk])
    run_hi = np.where(sl_on_fill, np.maximum(E, X), np.maximum(pre_hi, bar_hi))
    run_lo = np.where(sl_on_fill, np.minimum(E, X), np.minimum(pre_lo, bar_lo))
    mae = np.where(side > 0, (run_lo - E) / E, (E - run_hi) / E)
    mfe = np.where(side > 0, (run_hi - E) / E, (E - run_lo) / E)

    entry_pos = pos + 1 + fb
    exit_pos = np.where(sl_on_fill, entry_pos, entry_pos + 1 + kk)
    hold = np.maximum(exit_pos - entry_pos, 1)

    return pd.DataFrame(dict(
        pos=pos, side=side.astype(np.int8), filled=filled, entry_pos=entry_pos, exit_pos=exit_pos,
        hold_min=hold, entry_px=E, exit_px=X, tp_bp=1e4 * tp, sl_bp=1e4 * sl,
        exit_type=exit_type, entry_maker=entry_maker, gross_ret=gross, fee_ret=fee,
        slip_bp=1e4 * slip, net_ret=net, mae=mae, mfe=mfe, sigma15=sig, adv=adv, avg1m=avg1m,
    ))


def uniqueness_weights(ev: pd.DataFrame, n_bars: int) -> np.ndarray:
    """Lopez de Prado average uniqueness: mean over the trade's life of 1/concurrency."""
    diff = np.zeros(n_bars + 2)
    np.add.at(diff, ev["entry_pos"].values, 1)
    np.add.at(diff, ev["exit_pos"].values + 1, -1)
    conc = np.maximum(np.cumsum(diff)[:n_bars + 1], 1)
    inv_c = np.concatenate([[0.0], np.cumsum(1.0 / conc)])
    a, b = ev["entry_pos"].values, ev["exit_pos"].values
    return (inv_c[b + 1] - inv_c[a]) / (b - a + 1)


# ----------------------------------------------------------------- reporting
def stats(g: pd.DataFrame) -> pd.Series:
    t = g[g.filled]
    if len(t) == 0:
        return pd.Series(dict(signals=len(g), trades=0))
    win = t.net_ret > 0
    w, lo = t.net_ret[win], t.net_ret[~win]
    pf = w.sum() / max(-lo.sum(), 1e-12)
    return pd.Series(dict(
        signals=len(g), trades=len(t), fill_rate=len(t) / len(g),
        win_rate=win.mean(), gross_win_rate=(t.gross_ret > 0).mean(),
        avg_win_bp=1e4 * w.mean() if len(w) else 0.0, avg_loss_bp=1e4 * lo.mean() if len(lo) else 0.0,
        payoff=(w.mean() / -lo.mean()) if len(w) and len(lo) else np.nan,
        exp_net_bp=1e4 * t.net_ret.mean(), exp_gross_bp=1e4 * t.gross_ret.mean(),
        fee_bp=1e4 * t.fee_ret.mean(), profit_factor=pf,
        tp_share=(t.exit_type == "tp").mean(), sl_share=(t.exit_type == "sl").mean(),
        hold_med=t.hold_min.median(), hold_le10=(t.hold_min <= 10).mean(), hold_le15=(t.hold_min <= 15).mean(),
        t_stat=(t.net_ret.mean() / (t.net_ret.std(ddof=1) / np.sqrt(len(t)))) if len(t) > 2 else np.nan,
    ))


def null_benchmark(arrs, events: pd.DataFrame, mode: str, ref_notional: float,
                   reps: int = 20, seed: int = 11) -> pd.DataFrame:
    """Random entries, random side, same symbols / barriers / counts / tradeable minutes.

    If a strategy's win rate is no better than this, its win rate comes from the
    barrier geometry (small TP, wide SL), not from any edge.
    """
    rng = np.random.default_rng(seed)
    out = []
    for strat, g in events.groupby("strategy"):
        bar = C.STRATEGY_BARRIERS[strat]
        wins, exps = [], []
        for _ in range(reps):
            res = []
            for sym, gs in g.groupby("symbol"):
                a = arrs[sym]
                cand = np.flatnonzero(a["tradeable"].astype(bool) & a["is_active"].astype(bool)
                                      & np.isfinite(a["sigma15"]))
                if len(cand) == 0:
                    continue
                p = np.sort(rng.choice(cand, size=len(gs), replace=True))
                sd = rng.choice([-1, 1], size=len(p))
                lab = label(a, p, sd, bar, mode, ref_notional)
                if len(lab):
                    res.append(lab[lab.filled])
            if res:
                r = pd.concat(res)
                wins.append((r.net_ret > 0).mean())
                exps.append(1e4 * r.net_ret.mean())
        out.append(dict(strategy=strat, null_win_rate=np.mean(wins), null_win_p95=np.percentile(wins, 95),
                        null_exp_net_bp=np.mean(exps), null_exp_p95=np.percentile(exps, 95)))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3: signals + labels")
    ap.add_argument("--mode", choices=("maker_entry", "taker"), default=C.EXECUTION_MODE)
    ap.add_argument("--null-reps", type=int, default=20)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    syms = sorted(p.stem for p in FEAT_DIR.glob("*.parquet"))
    ref_notional = notional_usd_per_trade(C.RISK.capital_inr)
    log.info("Execution mode %s | reference notional $%.0f per trade (Rs%.0f x %gx / %d concurrent)",
             args.mode, ref_notional, C.RISK.capital_inr, C.RISK.leverage, C.RISK.max_concurrent)
    log.info("Round-trip fee: maker-in/maker-out %.2f bp | maker-in/taker-out %.2f bp | taker/taker %.2f bp",
             2e4 * C.COSTS.fee_rate(True), 1e4 * (C.COSTS.fee_rate(True) + C.COSTS.fee_rate(False)),
             2e4 * C.COSTS.fee_rate(False))

    all_ev, arrs = [], {}
    with timed(log, "signal generation + labelling"):
        for s in syms:
            f = pd.read_parquet(FEAT_DIR / f"{s}.parquet", columns=SIG_COLS)
            r = pd.read_parquet(REG_DIR / f"{s}.parquet",
                                columns=["trend_regime", "vol_regime", "regime_key", "hmm_state", "mkt_bias"])
            r = r.reindex(f.index)
            if f["tradeable"].sum() == 0:
                continue
            a = {k: f[k].to_numpy(dtype=np.float64) for k in
                 ("open", "high", "low", "close", "volume", "sigma15", "adv_24h_usd", "avg_1m_notional")}
            a["tradeable"] = f["tradeable"].to_numpy()
            a["is_active"] = f["is_active"].to_numpy()
            arrs[s] = a
            gate = (f.tradeable == 1) & (f.is_active == 1) & f.sigma15.notna() & (f.sigma15 > 0)
            sym_ev = []
            for name, fn in STRATEGIES.items():
                if name == "ou_residual" and s == C.MARKET_SYMBOL:
                    continue
                sd = np.where(gate.values, fn(f, r), 0)
                p = np.flatnonzero(sd != 0)
                if len(p) == 0:
                    continue
                p = apply_cooldown(p, C.SIGNAL_COOLDOWN_MIN)
                lab = label(a, p, sd[p].astype(np.int64), C.STRATEGY_BARRIERS[name], args.mode, ref_notional)
                if len(lab) == 0:
                    continue
                lab["strategy"] = name
                sym_ev.append(lab)
            if not sym_ev:
                continue
            ev = pd.concat(sym_ev, ignore_index=True)
            ev["symbol"] = s
            ev["time"] = f.index[ev["pos"].values]
            ev["entry_time"] = f.index[ev["entry_pos"].values]
            ev["exit_time"] = f.index[np.minimum(ev["exit_pos"].values, len(f) - 1)]
            rr = r.iloc[ev["pos"].values]
            for col in ("trend_regime", "vol_regime", "regime_key", "hmm_state", "mkt_bias"):
                ev[col] = rr[col].values
            ev["session"] = f["session"].values[ev["pos"].values]
            filled = ev[ev.filled]
            w = pd.Series(np.nan, index=ev.index)
            if len(filled):
                w.loc[filled.index] = uniqueness_weights(filled, len(f))
            ev["w_unique"] = w.values
            all_ev.append(ev)

    events = pd.concat(all_ev, ignore_index=True).sort_values("time").reset_index(drop=True)
    events["event_id"] = np.arange(len(events))
    events["exit_type"] = events["exit_type"].astype("category")
    events["strategy"] = events["strategy"].astype("category")
    save_parquet(events, OUT / "events.parquet")

    base = events.groupby("strategy", observed=True).apply(stats).reset_index()
    base.to_csv(OUT / "baseline_by_strategy.csv", index=False)
    events["trend"] = events.trend_regime.map(TREND_NAMES)
    events["vol"] = events.vol_regime.map(VOL_NAMES)
    events["sess"] = events.session.map(SESSION_NAMES)
    events.groupby(["strategy", "trend", "vol"], observed=True).apply(stats).reset_index() \
        .to_csv(OUT / "baseline_by_strategy_regime.csv", index=False)
    events.groupby(["strategy", "sess"], observed=True).apply(stats).reset_index() \
        .to_csv(OUT / "baseline_by_strategy_session.csv", index=False)
    events.groupby(["strategy", "symbol"], observed=True).apply(stats).reset_index() \
        .to_csv(OUT / "baseline_by_strategy_symbol.csv", index=False)

    if args.null_reps > 0:
        with timed(log, f"null benchmark ({args.null_reps} reps)"):
            nb = null_benchmark(arrs, events[events.filled], args.mode, ref_notional, reps=args.null_reps)
        nb.to_csv(OUT / "null_benchmark.csv", index=False)
    else:          # live 4h retrain: skip the benchmark, keep the last one on disk
        nb = pd.read_csv(OUT / "null_benchmark.csv") if (OUT / "null_benchmark.csv").exists() else \
            pd.DataFrame(dict(strategy=base.strategy, null_win_rate=np.nan, null_exp_net_bp=np.nan))

    view = base.merge(nb, on="strategy", how="left")
    cols = ["strategy", "signals", "trades", "fill_rate", "win_rate", "null_win_rate", "avg_win_bp",
            "avg_loss_bp", "exp_gross_bp", "fee_bp", "exp_net_bp", "null_exp_net_bp", "t_stat",
            "hold_med", "hold_le15"]
    pd.set_option("display.width", 250)
    log.info("PRIMARY SIGNALS, NO ML (%s):\n%s", args.mode, view[cols].round(3).to_string(index=False))
    t = events[events.filled]
    log.info("ALL: %d trades | win %.1f%% | exp net %.2f bp | gross %.2f bp | fees %.2f bp | "
             "hold<=10m %.1f%% hold<=15m %.1f%%", len(t), 100 * (t.net_ret > 0).mean(),
             1e4 * t.net_ret.mean(), 1e4 * t.gross_ret.mean(), 1e4 * t.fee_ret.mean(),
             100 * (t.hold_min <= 10).mean(), 100 * (t.hold_min <= 15).mean())
    return 0


if __name__ == "__main__":
    sys.exit(main())
