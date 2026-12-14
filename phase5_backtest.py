#!/usr/bin/env python3
"""
PHASE 5 - Portfolio backtest and statistical validation
=======================================================

    python phase5_backtest.py
    python phase5_backtest.py --ev-min-bp 2 --fee-mult 1.0

Input : phase3 events, phase4 out-of-sample predictions
Output -> phase5_backtest/
    policy_comparison.csv      every policy: return, DD, Sharpe, win rate, holds...
    trades_<policy>.csv        trade list of the chosen policies
    equity_<policy>.csv        equity curve
    breakdown_<policy>_*.csv   by strategy / symbol / session / regime / exit type
    cost_sensitivity.csv       chosen policy at 0.5x .. 2x fees
    random_selection_test.csv  does the ML selection beat random subsets?
    threshold_sweep.csv        EV threshold sweep (selection half vs holdout half)
    validation.json            PSR, deflated Sharpe, bootstrap CI, verdict
    *.png                      equity curves, drawdown, holding-time histogram

Account model
-------------
Rs10,000 margin, fixed 10x leverage, up to RISK.max_concurrent positions, each
using equity/max_concurrent of margin (so full Rs1 lakh notional when all slots
are in use). Positions are rounded DOWN to whole contracts; if one contract is
too big, the trade is skipped. At 10x isolated margin, an adverse move of
(1/10 - maintenance) liquidates the position, which is checked against each
trade's maximum adverse excursion. A daily loss of RISK.daily_loss_limit
(IST calendar day) stops new entries until the next day.

Decision rule (this is where the ML is used)
--------------------------------------------
For a candidate with calibrated P(win) = p from phase 4:
    EV = p * E[net win | strategy] - (1 - p) * E[net loss | strategy]
where the conditional means are estimated from trades that CLOSED before the
decision time (expanding, no look-ahead). Trade only if EV > ev_min_bp.
The threshold is chosen on the first half of the out-of-sample period and
reported on the untouched second half.
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats as sst

import config as C
from common import SESSION_NAMES, contract_values, get_logger, save_json, taker_slippage_bp

OUT = C.P5_DIR
log = get_logger("phase5", OUT / "phase5.log")
IST = pd.Timedelta(hours=5, minutes=30)

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


# ============================================================ inputs
def load_candidates() -> pd.DataFrame:
    ev = pd.read_parquet(C.P3_DIR / "events.parquet")
    ev = ev[ev.filled].copy()
    oof = pd.read_parquet(C.P4_DIR / "oof_predictions.parquet")
    pcols = [c for c in oof.columns if c.startswith("p_")]
    df = ev.merge(oof[["event_id"] + pcols], on="event_id", how="inner")
    df = df[df["p_ens"].notna()].sort_values("entry_time").reset_index(drop=True)
    cv = contract_values()
    df["contract_value"] = df["symbol"].map(cv)
    return df


def conditional_payoffs(df: pd.DataFrame, hist: pd.DataFrame, prior_n: int = 30) -> pd.DataFrame:
    """E[net | win] and E[net | loss] per strategy, estimated ONLY from trades in
    `hist` (all phase-3 fills, including the burn-in period) that had CLOSED
    before each candidate's signal time. Shrunk toward the pooled median of
    already-closed trades with a `prior_n`-trade prior."""
    df = df.copy()
    ew = np.full(len(df), np.nan)
    el = np.full(len(df), np.nan)
    h = hist.sort_values("exit_time")
    g_win = h.loc[h.net_ret > 0, "net_ret"].iloc[:500].median()      # early-sample prior only
    g_loss = h.loc[h.net_ret <= 0, "net_ret"].iloc[:500].median()
    for strat, g in df.groupby("strategy", observed=True):
        hs = h[h.strategy == strat]
        ex_t = hs["exit_time"].values
        nr = hs["net_ret"].values
        win_cum, win_n = np.cumsum(np.where(nr > 0, nr, 0)), np.cumsum(nr > 0)
        loss_cum, loss_n = np.cumsum(np.where(nr <= 0, nr, 0)), np.cumsum(nr <= 0)
        k = np.searchsorted(ex_t, g["time"].values, side="left")   # exit strictly before signal
        j = np.maximum(k - 1, 0)
        has = k > 0
        wn, ws = np.where(has, win_n[j], 0), np.where(has, win_cum[j], 0.0)
        ln, ls = np.where(has, loss_n[j], 0), np.where(has, loss_cum[j], 0.0)
        ew[g.index] = (ws + prior_n * g_win) / (wn + prior_n)
        el[g.index] = (ls + prior_n * g_loss) / (ln + prior_n)
    df["e_win"], df["e_loss"] = ew, el
    return df


# ============================================================ simulation
def simulate(df: pd.DataFrame, take: np.ndarray, fee_mult: float = 1.0,
             risk: C.Risk = C.RISK) -> pd.DataFrame:
    """Event-driven account simulation over candidate trades flagged in `take`."""
    cand = df[take].sort_values("entry_time")
    equity = risk.capital_inr
    open_pos: List[tuple] = []          # (exit_time, symbol, pnl_inr)
    trades = []
    day_key, day_start_eq, day_pnl, day_trades, halted = None, equity, 0.0, 0, False
    liq_move = 1.0 / risk.leverage - risk.maintenance_margin
    fee_maker, fee_taker = C.COSTS.fee_rate(True) * fee_mult, C.COSTS.fee_rate(False) * fee_mult

    def settle(until):
        nonlocal equity, day_pnl
        still = []
        for ex, sym, pnl in sorted(open_pos, key=lambda z: z[0]):
            if ex <= until:
                equity += pnl
                day_pnl += pnl
            else:
                still.append((ex, sym, pnl))
        return still

    for r in cand.itertuples(index=False):
        open_pos = settle(r.time)
        d = (pd.Timestamp(r.time) + IST).date()
        if d != day_key:
            day_key, day_start_eq, day_pnl, day_trades, halted = d, equity, 0.0, 0, False
        if halted or day_pnl <= -risk.daily_loss_limit * day_start_eq:
            halted = True
            continue
        if day_trades >= risk.max_trades_per_day or len(open_pos) >= risk.max_concurrent:
            continue
        if any(s == r.symbol for _, s, _ in open_pos):
            continue
        base_eq = equity if risk.compound else risk.capital_inr
        if base_eq <= 0:
            break
        margin = base_eq / risk.max_concurrent
        notional_usd = margin * risk.leverage / risk.usd_inr
        cval_usd = r.entry_px * r.contract_value
        n_ct = int(np.floor(notional_usd / cval_usd)) if cval_usd > 0 else 0
        if n_ct < 1:
            continue
        act_usd = n_ct * cval_usd
        # re-price slippage for the ACTUAL order size (phase 3 used a reference size)
        slip = float(taker_slippage_bp(np.array([act_usd]), np.array([r.adv]), np.array([r.avg1m]))[0]) / 1e4
        legs = int(not r.entry_maker) + int(r.exit_type != "tp")
        gross_ex_slip = r.gross_ret + legs * r.slip_bp / 1e4
        gross = gross_ex_slip - legs * slip
        fee = (fee_maker if r.entry_maker else fee_taker) + (fee_taker if r.exit_type != "tp" else fee_maker)
        liquidated = r.mae <= -liq_move
        net = -(liq_move + fee) if liquidated else gross - fee
        pnl = act_usd * risk.usd_inr * net
        open_pos.append((r.exit_time, r.symbol, pnl))
        day_trades += 1
        trades.append(dict(time=r.time, entry_time=r.entry_time, exit_time=r.exit_time, symbol=r.symbol,
                           strategy=r.strategy, side=r.side, session=r.session, trend_regime=r.trend_regime,
                           hmm_state=r.hmm_state, exit_type=r.exit_type, hold_min=r.hold_min, contracts=n_ct,
                           notional_inr=act_usd * risk.usd_inr, margin_inr=margin, net_ret=net, gross_ret=gross,
                           fee_ret=fee, pnl_inr=pnl, liquidated=liquidated, p=getattr(r, "p_sel", np.nan)))
    settle(pd.Timestamp.max.tz_localize("UTC"))
    t = pd.DataFrame(trades)
    if len(t):
        t = t.sort_values("exit_time").reset_index(drop=True)
        t["equity"] = risk.capital_inr + t["pnl_inr"].cumsum()
    return t


# ============================================================ metrics
def _ist_day(ts) -> pd.Series:
    return (pd.to_datetime(ts) + IST).dt.tz_localize(None).dt.normalize()


def daily_returns(t: pd.DataFrame, start, end, cap: float) -> pd.Series:
    d0 = (pd.Timestamp(start) + IST).tz_localize(None).normalize()
    d1 = (pd.Timestamp(end) + IST).tz_localize(None).normalize()
    days = pd.date_range(d0, d1, freq="D")
    if len(t) == 0:
        return pd.Series(0.0, index=days)
    pnl = t.groupby(_ist_day(t["exit_time"]))["pnl_inr"].sum().reindex(days, fill_value=0.0)
    prev = (cap + pnl.cumsum()).shift(1).fillna(cap)
    return pnl / prev


def metrics(t: pd.DataFrame, start, end, cap: float = C.RISK.capital_inr) -> Dict:
    dr = daily_returns(t, start, end, cap)
    n_days = len(dr)
    if len(t) == 0:
        return dict(trades=0, days=n_days, total_return_pct=0.0, sharpe=0.0)
    eq = np.r_[cap, t["equity"].values]
    dd = eq / np.maximum.accumulate(eq) - 1
    wins, losses = t[t.pnl_inr > 0], t[t.pnl_inr <= 0]
    sd = dr.std(ddof=1)
    down = dr[dr < 0].std(ddof=1)
    streak = (t.pnl_inr <= 0).astype(int).groupby((t.pnl_inr > 0).cumsum()).sum().max()
    return dict(
        trades=len(t), days=n_days, trades_per_day=len(t) / max(n_days, 1),
        final_equity=float(eq[-1]), total_return_pct=100 * (eq[-1] / cap - 1),
        max_drawdown_pct=100 * float(dd.min()),
        sharpe=float(np.sqrt(365) * dr.mean() / sd) if sd > 0 else 0.0,
        sortino=float(np.sqrt(365) * dr.mean() / down) if down and down > 0 else np.nan,
        pct_days_positive=100 * float((dr > 0).mean()),
        win_rate=100 * len(wins) / len(t),
        avg_win_inr=float(wins.pnl_inr.mean()) if len(wins) else 0.0,
        avg_loss_inr=float(losses.pnl_inr.mean()) if len(losses) else 0.0,
        payoff=float(wins.pnl_inr.mean() / -losses.pnl_inr.mean()) if len(wins) and len(losses) else np.nan,
        profit_factor=float(wins.pnl_inr.sum() / -losses.pnl_inr.sum()) if len(losses) and losses.pnl_inr.sum() < 0 else np.inf,
        exp_net_bp=1e4 * float(t.net_ret.mean()), exp_gross_bp=1e4 * float(t.gross_ret.mean()),
        fees_inr=float((t.fee_ret * t.notional_inr).sum()),
        gross_pnl_inr=float((t.gross_ret * t.notional_inr).sum()),
        hold_median_min=float(t.hold_min.median()),
        hold_le10_pct=100 * float((t.hold_min <= 10).mean()),
        hold_le15_pct=100 * float((t.hold_min <= 15).mean()),
        max_losing_streak=int(streak) if pd.notna(streak) else 0,
        liquidations=int(t.liquidated.sum()),
        _daily=dr,
    )


def psr(sr_hat: float, sr_star: float, n: int, skew: float, kurt: float) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012), per-period SR."""
    den = np.sqrt(max(1e-12, 1 - skew * sr_hat + (kurt - 1) / 4 * sr_hat ** 2))
    return float(sst.norm.cdf((sr_hat - sr_star) * np.sqrt(max(n - 1, 1)) / den))


def deflated_sharpe(dr: pd.Series, trial_srs: List[float]) -> Dict:
    """DSR: PSR against the SR a best-of-N search would produce by luck."""
    x = dr.values
    n = len(x)
    sr = x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else 0.0
    N = max(len(trial_srs), 1)
    var_sr = np.var(trial_srs, ddof=1) if len(trial_srs) > 1 else 1.0 / n
    g = 0.5772156649
    e_max = np.sqrt(var_sr) * ((1 - g) * sst.norm.ppf(1 - 1 / N) + g * sst.norm.ppf(1 - 1 / (N * np.e))) if N > 1 else 0.0
    sk, ku = float(sst.skew(x)), float(sst.kurtosis(x, fisher=False))
    return dict(sr_daily=float(sr), sr_annual=float(sr * np.sqrt(365)), n_days=n, n_trials=N,
                psr_vs_0=psr(sr, 0.0, n, sk, ku), sr_star_daily=float(e_max),
                dsr=psr(sr, e_max, n, sk, ku), skew=sk, kurtosis=ku)


def stationary_bootstrap_ci(x: np.ndarray, stat, reps: int = 2000, mean_block: float = 5.0, seed: int = 3):
    """Politis-Romano stationary bootstrap; preserves serial dependence."""
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty(reps)
    p = 1.0 / mean_block
    for b in range(reps):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        for i in range(1, n):
            idx[i] = rng.integers(n) if rng.random() < p else (idx[i - 1] + 1) % n
        out[b] = stat(x[idx])
    return np.percentile(out, [2.5, 50, 97.5])


# ============================================================ policies
def decide(df: pd.DataFrame, pcol: str, ev_min_bp: float) -> np.ndarray:
    p = df[pcol].values
    ev = p * df["e_win"].values + (1 - p) * df["e_loss"].values
    return np.isfinite(p) & (1e4 * ev > ev_min_bp)


def plot_equity(curves: Dict[str, pd.DataFrame], path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for i, (name, t) in enumerate(curves.items()):
        if len(t) == 0:
            continue
        x = list(pd.to_datetime(t["exit_time"]).dt.tz_localize(None))
        y = [C.RISK.capital_inr] + list(t["equity"].values)
        ax.plot([x[0]] + x, y, lw=1.6, color=PALETTE[i % 8], label=name)
    ax.axhline(C.RISK.capital_inr, color=MUTED, lw=0.8, ls="--")
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_ylabel("Equity (Rs)", color=INK2)
    ax.grid(color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_holds(t: pd.DataFrame, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    # edges at .5 so the 1-5, 6-10, 11-15 minute buckets line up with the markers
    bins = np.arange(0.5, max(95, int(t.hold_min.max()) + 5), 5)
    ax.hist(t.hold_min, bins=bins, color=PALETTE[0], edgecolor=SURFACE, linewidth=2)
    for (v, lab), yf in zip(((10.5, "<=10 min"), (15.5, "<=15 min")), (0.93, 0.83)):
        ax.axvline(v, color=MUTED, lw=0.9, ls="--")
        ax.text(v + 0.8, ax.get_ylim()[1] * yf, lab, color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_xlabel("Holding time (minutes)", color=INK2)
    ax.set_ylabel("Trades", color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ============================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5: backtest")
    ap.add_argument("--ev-min-bp", type=float, default=None,
                    help="fix the EV threshold instead of selecting it on the first half")
    ap.add_argument("--fee-mult", type=float, default=1.0)
    ap.add_argument("--random-reps", type=int, default=300)
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    hist = pd.read_parquet(C.P3_DIR / "events.parquet", columns=["strategy", "exit_time", "net_ret", "filled"])
    hist = hist[hist.filled]
    df = conditional_payoffs(load_candidates(), hist)
    start, end = df["entry_time"].min(), df["exit_time"].max()
    mid = df["time"].quantile(0.5)
    sel, hold = (df["time"] < mid).values, (df["time"] >= mid).values
    log.info("OOS candidates: %d from %s to %s | selection half < %s <= holdout half",
             len(df), start, end, mid)

    pcols = [c for c in df.columns if c.startswith("p_")]
    grid = [-5.0, -2.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0]

    # ---------------------------------------------- threshold sweep (all models)
    sweep, trial_srs = [], []
    for pc in pcols:
        for thr in grid:
            take = decide(df, pc, thr)
            for part, mask in (("selection", sel), ("holdout", hold)):
                t = simulate(df, take & mask, args.fee_mult)
                m = metrics(t, df.loc[mask, "entry_time"].min(), df.loc[mask, "exit_time"].max())
                m.pop("_daily", None)
                sweep.append(dict(model=pc, ev_min_bp=thr, part=part, **m))
                if part == "selection":
                    trial_srs.append(m.get("sharpe", 0.0) / np.sqrt(365))
    sw = pd.DataFrame(sweep)
    sw.to_csv(OUT / "threshold_sweep.csv", index=False)

    # choose model+threshold on the SELECTION half only
    s_sel = sw[(sw.part == "selection") & (sw.trades >= 30)]
    if args.ev_min_bp is not None:
        best_model, best_thr = "p_ens", args.ev_min_bp
    elif len(s_sel):
        b = s_sel.sort_values("sharpe", ascending=False).iloc[0]
        best_model, best_thr = b.model, float(b.ev_min_bp)
    else:
        best_model, best_thr = "p_ens", 0.0
    log.info("Selected on first half: model=%s ev_min=%.1f bp (from %d model x threshold trials)",
             best_model, best_thr, len(trial_srs))

    # ---------------------------------------------- policies over the whole OOS period
    policies = {
        "no_ml_all_signals": np.ones(len(df), dtype=bool),
        f"ml_{best_model}_ev>{best_thr:g}": decide(df, best_model, best_thr),
        "ml_p_ens_ev>0": decide(df, "p_ens", 0.0),
    }
    results, curves, tlists = [], {}, {}
    for name, take in policies.items():
        df["p_sel"] = df[best_model] if "ml_" in name else np.nan
        for part, mask in (("full_oos", np.ones(len(df), bool)), ("holdout", hold)):
            t = simulate(df, take & mask, args.fee_mult)
            m = metrics(t, df.loc[mask, "entry_time"].min(), df.loc[mask, "exit_time"].max())
            m.pop("_daily", None)
            results.append(dict(policy=name, part=part, candidates=int((take & mask).sum()), **m))
            if part == "full_oos":
                curves[name] = t
                tlists[name] = t
    res = pd.DataFrame(results)
    res.to_csv(OUT / "policy_comparison.csv", index=False)

    chosen = f"ml_{best_model}_ev>{best_thr:g}"
    for name, t in tlists.items():
        safe = name.replace(">", "gt").replace(".", "_")
        t.to_csv(OUT / f"trades_{safe}.csv", index=False)
        if len(t):
            t[["exit_time", "equity"]].to_csv(OUT / f"equity_{safe}.csv", index=False)
            t["sess"] = t["session"].map(SESSION_NAMES)
            for by in ("strategy", "symbol", "sess", "trend_regime", "hmm_state", "exit_type"):
                g = t.groupby(by, observed=True).agg(
                    trades=("pnl_inr", "size"), pnl_inr=("pnl_inr", "sum"),
                    win_rate=("pnl_inr", lambda x: 100 * (x > 0).mean()),
                    exp_net_bp=("net_ret", lambda x: 1e4 * x.mean()),
                    hold_med=("hold_min", "median")).reset_index()
                g.to_csv(OUT / f"breakdown_{safe}_{by}.csv", index=False)

    # ---------------------------------------------- random-selection test (holdout)
    take_best = policies[chosen] & hold
    k = int(take_best.sum())
    t_best = simulate(df, take_best, args.fee_mult)
    real_exp = 1e4 * t_best.net_ret.mean() if len(t_best) else np.nan
    rng = np.random.default_rng(5)
    pool = np.flatnonzero(hold)
    rnd = []
    if k >= 10:
        for _ in range(args.random_reps):
            m = np.zeros(len(df), bool)
            m[rng.choice(pool, size=k, replace=False)] = True
            tr = simulate(df, m, args.fee_mult)
            if len(tr):
                rnd.append(1e4 * tr.net_ret.mean())
    rnd = np.array(rnd)
    p_val = float((rnd >= real_exp).mean()) if len(rnd) else np.nan
    pd.DataFrame(dict(random_exp_net_bp=rnd)).to_csv(OUT / "random_selection_test.csv", index=False)

    # ---------------------------------------------- cost sensitivity
    cs = []
    for fm in (0.0, 0.5, 1.0, 1.5, 2.0):
        t = simulate(df, policies[chosen], fm)
        m = metrics(t, start, end)
        m.pop("_daily", None)
        cs.append(dict(fee_mult=fm, **{k2: m.get(k2) for k2 in
                                        ("trades", "total_return_pct", "max_drawdown_pct", "sharpe",
                                         "win_rate", "exp_net_bp", "exp_gross_bp")}))
    pd.DataFrame(cs).to_csv(OUT / "cost_sensitivity.csv", index=False)

    # ---------------------------------------------- validation on the holdout
    mh = metrics(t_best, df.loc[hold, "entry_time"].min(), df.loc[hold, "exit_time"].max())
    dr = mh.pop("_daily")
    dsr = deflated_sharpe(dr, trial_srs)
    ci = stationary_bootstrap_ci(dr.values, lambda x: np.sqrt(365) * x.mean() / (x.std(ddof=1) + 1e-12)) \
        if len(dr) > 5 else [np.nan] * 3
    verdict = ("PASS" if (dsr["dsr"] > 0.95 and mh.get("total_return_pct", 0) > 0 and p_val < 0.05)
               else "FAIL")
    val = dict(chosen_model=best_model, chosen_ev_min_bp=best_thr, holdout=mh, deflated_sharpe=dsr,
               sharpe_bootstrap_95ci=list(map(float, ci)), random_selection_p_value=p_val,
               holdout_exp_net_bp=real_exp,
               random_exp_net_bp_mean=float(rnd.mean()) if len(rnd) else None,
               verdict=verdict,
               verdict_rule="PASS needs DSR > 0.95 on the holdout AND positive holdout return AND "
                            "ML selection beating random subsets at p < 0.05")
    save_json(val, OUT / "validation.json")

    plot_equity({k2: v for k2, v in curves.items()}, OUT / "equity_curves.png",
                "Equity, Rs10,000 at 10x - out-of-sample walk-forward")
    if len(tlists.get(chosen, [])):
        plot_holds(tlists[chosen], OUT / "holding_time_hist.png", f"Holding time - {chosen}")

    pd.set_option("display.width", 250)
    show = ["policy", "part", "candidates", "trades", "trades_per_day", "total_return_pct", "max_drawdown_pct",
            "sharpe", "win_rate", "payoff", "profit_factor", "exp_gross_bp", "exp_net_bp",
            "hold_le10_pct", "hold_le15_pct", "liquidations"]
    log.info("POLICIES:\n%s", res[show].round(2).to_string(index=False))
    log.info("Cost sensitivity (chosen policy):\n%s", pd.DataFrame(cs).round(2).to_string(index=False))
    log.info("HOLDOUT validation: DSR=%.3f PSR(>0)=%.3f SR_ann=%.2f CI95=%s | ML vs random subsets: "
             "%.2f bp vs %.2f bp (p=%.3f) | VERDICT: %s",
             dsr["dsr"], dsr["psr_vs_0"], dsr["sr_annual"], np.round(ci, 2), real_exp,
             rnd.mean() if len(rnd) else np.nan, p_val, verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
