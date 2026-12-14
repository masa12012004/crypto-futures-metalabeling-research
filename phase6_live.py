#!/usr/bin/env python3
"""
PHASE 6 - Live / paper trading and the retrain schedulers
=========================================================

Terminal 1 (the trader; runs the 4-hourly fast retrain itself, in a subprocess):
    python phase6_live.py trade                  # PAPER trading on live Delta data (default)
    python phase6_live.py trade --live           # real orders (see the safety gates below)

Terminal 2 (the daily full retrain, in parallel):
    python phase6_live.py retrain-daily --loop

Other:
    python phase6_live.py retrain-fast           # what the trader launches every 4h
    python phase6_live.py replay --start 2026-09-20 --days 2
                                                 # replay history through the EXACT live code
                                                 # path with the paper broker (offline test)

Output -> phase6_live/
    decisions.csv     every signal the engine saw: p, EV, taken or why not
    trades.csv        paper/live fills and exits with P&L
    orders.log        every exchange request/response (live mode)
    hmm_live.pkl      market-regime HMM fitted by the daily job
    state.json        equity, open positions, day P&L (survives restarts)
    trader.log

Safety gates for --live (all must hold)
---------------------------------------
1. phase5_backtest/validation.json exists and its verdict is PASS
   (override only with --override-validation, and you should not).
2. Environment variable DELTA_LIVE_CONFIRM=YES.
3. Leverage for each product is set to 10x through the API, or the product is
   skipped.
4. Daily loss limit, max concurrent positions, one position per symbol, max
   trades per day - identical to the backtest.
5. Every entry is post-only (maker); TP is a reduce-only post-only limit; SL is
   a reduce-only stop-market. A position is never left without a stop.

The live order paths are written against Delta's documented v2 API but could
not be exercised from the build environment. Run paper mode first, then --live
with the smallest size, and watch orders.log.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config as C
from common import contract_values, get_logger, list_symbols, read_ohlcv, taker_slippage_bp
import phase1_features as P1
import phase2_regimes as P2
import phase3_signals as P3
import phase4_ml as P4

OUT = C.P6_DIR
OUT.mkdir(parents=True, exist_ok=True)
log = get_logger("phase6", OUT / "trader.log")
IST = pd.Timedelta(hours=5, minutes=30)
FEATURE_DAYS = 8          # trailing history recomputed each minute (7-day vol rank + margin)
HMM_DAYS = 31


# ======================================================== data
class MarketData:
    """In-memory 1m candles per symbol; appends new candles to the CSVs too."""

    def __init__(self, symbols: List[str], replay: bool = False, client=None):
        self.symbols = symbols
        self.client = client
        self.replay = replay
        self.frames: Dict[str, pd.DataFrame] = {}
        for s in symbols:
            try:
                self.frames[s] = read_ohlcv(s)
            except FileNotFoundError:
                self.frames[s] = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        self.lock = threading.Lock()

    def _fetch(self, s: str, start: int, end: int) -> List[dict]:
        try:
            p = self.client.request("GET", "/v2/history/candles",
                                    params={"resolution": "1m", "symbol": s, "start": start, "end": end})
            return p.get("result") or []
        except Exception as exc:                                # noqa: BLE001
            log.warning("candle fetch %s failed: %s", s, exc)
            return []

    def update(self, now_ts: int) -> None:
        """Pull candles that CLOSED since the last stored one (live mode)."""
        last_closed = (now_ts // 60) * 60 - 60                  # open time of the last complete bar
        jobs = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for s in self.symbols:
                f = self.frames[s]
                last = int(f.index[-1].timestamp()) if len(f) else last_closed - 3600
                if last >= last_closed:
                    continue
                jobs[s] = ex.submit(self._fetch, s, last + 60, last_closed)
        for s, fut in jobs.items():
            rows = [r for r in fut.result() if int(r["time"]) <= last_closed]
            if not rows:
                continue
            new = pd.DataFrame(rows)[["time", "open", "high", "low", "close", "volume"]].astype(float)
            new["time"] = new["time"].astype(np.int64)
            new = new.drop_duplicates("time").sort_values("time")
            f = self.frames[s]
            if len(f):
                new = new[new["time"] > int(f.index[-1].timestamp())]
            if new.empty:
                continue
            path = C.DATA_DIR / f"{s}.csv"
            out = new.copy()
            out.insert(1, "datetime_utc", pd.to_datetime(out["time"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S"))
            with self.lock:
                out.to_csv(path, mode="a", header=not path.exists(), index=False)
            new.index = pd.to_datetime(new["time"], unit="s", utc=True)
            self.frames[s] = pd.concat([f, new.drop(columns="time")])

    def window(self, s: str, end: pd.Timestamp, days: float) -> pd.DataFrame:
        f = self.frames[s]
        return f.loc[end - pd.Timedelta(days=days): end]


def grid_to(raw: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """phase1.clean_grid, but extended to `end` so a symbol with no trade in the
    last minutes still has a (stale, flagged) row at the decision time."""
    if raw.empty:
        return raw
    g = P1.clean_grid(raw)
    if g.index[-1] < end:
        ext = pd.date_range(g.index[-1] + pd.Timedelta(minutes=1), end, freq="1min", tz="UTC")
        e = pd.DataFrame(index=ext)
        e["close"] = g["close"].iloc[-1]
        for c in ("open", "high", "low"):
            e[c] = e["close"]
        e["volume"] = 0.0
        e["is_filled"] = np.int8(1)
        g = pd.concat([g, e])
    return g


# ======================================================== regimes
class MarketRegime:
    """Daily-fitted 3-state HMM (forward-filtered) + BOCPD on BTC 15-minute bars."""

    def __init__(self):
        self.model = None
        self.mu = self.sd = self.order = None
        self.fitted_day = None
        p = OUT / "hmm_live.pkl"
        if p.exists():
            with open(p, "rb") as fh:
                d = pickle.load(fh)
            self.model, self.mu, self.sd, self.order, self.fitted_day = (
                d["model"], d["mu"], d["sd"], d["order"], d["day"])

    def fit(self, btc_raw: pd.DataFrame, day: pd.Timestamp, save: bool = True) -> None:
        from hmmlearn.hmm import GaussianHMM
        mf = P1.clean_grid(btc_raw.loc[day - pd.Timedelta(days=30): day - pd.Timedelta(minutes=1)])
        b15 = P2.btc_15m(mf)
        X = b15[["r", "lrv"]].values
        if len(X) < 7 * 96:
            return
        mu, sd = X.mean(0), X.std(0) + 1e-9
        best, best_ll = None, -np.inf
        for seed in (1, 2, 3):
            m = GaussianHMM(n_components=3, covariance_type="full", n_iter=60, random_state=seed, min_covar=1e-3)
            try:
                m.fit((X - mu) / sd)
                ll = m.score((X - mu) / sd)
            except Exception:                                   # noqa: BLE001
                continue
            if ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            return
        self.model, self.mu, self.sd = best, mu, sd
        self.order = np.argsort(best.means_[:, 1])
        self.fitted_day = day
        if save:
            with open(OUT / "hmm_live.pkl.tmp", "wb") as fh:
                pickle.dump(dict(model=best, mu=mu, sd=sd, order=self.order, day=day), fh)
            os.replace(OUT / "hmm_live.pkl.tmp", OUT / "hmm_live.pkl")

    def frame(self, btc_feat: pd.DataFrame, btc_raw_long: pd.DataFrame) -> pd.DataFrame:
        """Market regime columns on btc_feat's 1m index (last value is 'now')."""
        idx = btc_feat.index
        out = pd.DataFrame(index=idx)
        b15 = P2.btc_15m(P1.clean_grid(btc_raw_long))
        if self.model is not None and len(b15) > 10:
            p = P2._forward_filter(self.model, (b15[["r", "lrv"]].values - self.mu) / self.sd)[:, self.order]
            hp = pd.DataFrame(p, index=b15.index, columns=["hmm_p0", "hmm_p1", "hmm_p2"])
            hp["hmm_state"] = np.argmax(p, axis=1)
        else:
            hp = pd.DataFrame(index=b15.index, data=dict(hmm_p0=np.nan, hmm_p1=np.nan, hmm_p2=np.nan, hmm_state=-1))
        wk = b15.iloc[-96 * 8:]
        z = (wk["r"] - wk["r"].rolling(96 * 7, min_periods=96).mean()) / \
            (wk["r"].rolling(96 * 7, min_periods=96).std() + 1e-12)
        cp, erl = P2.bocpd(z.fillna(0).clip(-8, 8).values)
        hp["cp_prob"] = pd.Series(cp, index=wk.index)
        hp["run_length"] = pd.Series(erl, index=wk.index)
        out = hp.reindex(idx.union(hp.index)).ffill().reindex(idx)
        out["hmm_state"] = out["hmm_state"].fillna(-1).astype(np.int8)
        bt, br = btc_feat["trend_t120"].astype(float), btc_feat.get("mkt_breadth60", pd.Series(0.5, index=idx))
        out["mkt_bias"] = np.where((bt > 2) & (br > 0.6), 2, np.where((bt < -2) & (br < 0.4), 0, 1)).astype(np.int8)
        return out


# ======================================================== models
class Models:
    def __init__(self):
        self.fast = self.full = None
        self.mt = {}
        self.reload()
        v = C.P5_DIR / "validation.json"
        self.validation = json.loads(v.read_text()) if v.exists() else {}
        self.choice = self.validation.get("chosen_model", "p_ens")
        self.ev_min_bp = float(self.validation.get("chosen_ev_min_bp", 0.0))

    def reload(self) -> None:
        for kind in ("fast", "full"):
            p = P4.PROD / kind / "bundle.pkl"
            if p.exists() and self.mt.get(kind) != p.stat().st_mtime:
                with open(p, "rb") as fh:
                    setattr(self, kind, pickle.load(fh))
                self.mt[kind] = p.stat().st_mtime
                log.info("loaded %s bundle (trained %s)", kind, getattr(self, kind).trained_at)

    def score(self, X: np.ndarray, S: np.ndarray) -> Dict[str, np.ndarray]:
        comb_p, comb_w = {}, {}
        for tag in ("fast", "full"):
            b = getattr(self, tag)
            if b is None or not b.models:
                continue
            for fam, p in b.predict(X, S).items():
                comb_p[f"p_{tag}_{fam}"] = p
                comb_w[f"p_{tag}_{fam}"] = b.weights.get(fam, 0.0)
        base = self.full.base_rate if self.full is not None else 0.4
        out = dict(comb_p)
        out["p_ens"] = P4.ensemble(comb_p, comb_w, base, len(X))
        return out


def strategy_payoffs() -> Dict[str, tuple]:
    """E[net|win], E[net|loss] per strategy from all closed phase-3 trades, shrunk
    toward the pooled median exactly as phase 5 does."""
    ev = pd.read_parquet(C.P3_DIR / "events.parquet", columns=["strategy", "net_ret", "filled", "exit_time"])
    ev = ev[ev.filled].sort_values("exit_time")
    gw = ev.loc[ev.net_ret > 0, "net_ret"].iloc[:500].median()
    gl = ev.loc[ev.net_ret <= 0, "net_ret"].iloc[:500].median()
    out = {}
    for s, g in ev.groupby("strategy", observed=True):
        w, l = g.net_ret[g.net_ret > 0], g.net_ret[g.net_ret <= 0]
        out[str(s)] = ((w.sum() + 30 * gw) / (len(w) + 30), (l.sum() + 30 * gl) / (len(l) + 30))
    return out


# ======================================================== signal engine
@dataclass
class Signal:
    time: pd.Timestamp
    symbol: str
    strategy: str
    side: int
    ref_px: float
    sigma15: float
    tp_bp: float
    sl_bp: float
    max_hold: int
    slip_bp: float
    adv: float
    avg1m: float
    p: float = np.nan
    ev_bp: float = np.nan
    take: bool = False
    reason: str = ""
    probs: dict = field(default_factory=dict)


class Engine:
    def __init__(self, data: MarketData, regime: MarketRegime, models: Models):
        self.data, self.regime, self.models = data, regime, models
        self.cv = contract_values()
        self.last_sig: Dict[tuple, pd.Timestamp] = {}
        self.payoffs = strategy_payoffs()
        self.mf = P4.FEAT_LIST["model_features"]
        self.sf = P4.FEAT_LIST["seq_features"]

    def step(self, t: pd.Timestamp) -> List[Signal]:
        """t = open time of the last COMPLETE 1m bar. Returns scored signals."""
        btc_raw_long = self.data.window(C.MARKET_SYMBOL, t, HMM_DAYS)
        feats: Dict[str, pd.DataFrame] = {}
        mkt = P1.base_features(C.MARKET_SYMBOL, grid_to(self.data.window(C.MARKET_SYMBOL, t, FEATURE_DAYS), t),
                               self.cv[C.MARKET_SYMBOL])
        for s in self.data.symbols:
            raw = self.data.window(s, t, FEATURE_DAYS)
            if len(raw) < 300 or s not in self.cv:
                continue
            g = grid_to(raw, t)
            feats[s] = P1.add_market_relative(P1.base_features(s, g, self.cv[s]), mkt)
        if C.MARKET_SYMBOL not in feats:
            return []
        # cross-section on the last row only (that is all the decision needs)
        last = {s: f.iloc[[-1]] for s, f in feats.items() if f.index[-1] == t}
        xs = P1.cross_sectional({s: f[P1.XS_COLS + ["tradeable"]] for s, f in last.items()})
        mreg = self.regime.frame(feats[C.MARKET_SYMBOL].join(xs[C.MARKET_SYMBOL]) if C.MARKET_SYMBOL in xs
                                 else feats[C.MARKET_SYMBOL], btc_raw_long)
        ref_notional = C.RISK.capital_inr * C.RISK.leverage / C.RISK.max_concurrent / C.RISK.usd_inr
        out: List[Signal] = []
        for s, f in feats.items():
            if s not in last:
                continue
            f = f.copy()
            for c in xs[s].columns:
                f[c] = np.nan
                f.loc[t, c] = xs[s][c].iloc[-1]
            r = P2.symbol_regimes(f).join(mreg.reindex(f.index))
            row = f.iloc[-1]
            if not (row.tradeable == 1 and row.is_active == 1 and row.sigma15 > 0):
                continue
            for name, fn in P3.STRATEGIES.items():
                if name == "ou_residual" and s == C.MARKET_SYMBOL:
                    continue
                side = int(np.asarray(fn(f, r))[-1])
                if side == 0:
                    continue
                key = (s, name)
                if key in self.last_sig and (t - self.last_sig[key]) < pd.Timedelta(minutes=C.SIGNAL_COOLDOWN_MIN):
                    continue
                self.last_sig[key] = t
                b = C.STRATEGY_BARRIERS[name]
                sig = float(row.sigma15)
                tp = max(b.tp_sigma * sig, b.min_tp_bp / 1e4)
                sl = min(b.sl_sigma * sig, b.max_sl_bp / 1e4)
                slip = float(taker_slippage_bp(np.array([ref_notional]), np.array([row.adv_24h_usd]),
                                               np.array([row.avg_1m_notional]))[0])
                sg = Signal(t, s, name, side, float(row.close), sig, 1e4 * tp, 1e4 * sl, b.max_hold_min,
                            slip, float(row.adv_24h_usd), float(row.avg_1m_notional))
                self._score(sg, f, r)
                out.append(sg)
        return out

    def _score(self, sg: Signal, f: pd.DataFrame, r: pd.DataFrame) -> None:
        tab_raw = pd.concat([f[self.mf].iloc[[-1]].reset_index(drop=True),
                             r[P4.REGIME_COLS].iloc[[-1]].reset_index(drop=True)], axis=1)
        M = np.nan_to_num(f[self.sf].to_numpy(np.float32)[-C.WF.seq_len:], nan=0.0, posinf=0.0, neginf=0.0)
        if len(M) < C.WF.seq_len:
            sg.reason = "short history"
            return
        X, S = P4.transform_inputs(tab_raw, M[None, :, :], [sg.side], [sg.strategy], [sg.tp_bp],
                                   [sg.sl_bp], [sg.slip_bp], [sg.sigma15])
        probs = self.models.score(X.to_numpy(np.float32), S)
        sg.probs = {k: float(v[0]) for k, v in probs.items()}
        p = sg.probs.get(self.models.choice, sg.probs.get("p_ens", np.nan))
        ew, el = self.payoffs.get(sg.strategy, (np.nan, np.nan))
        sg.p = p
        sg.ev_bp = 1e4 * (p * ew + (1 - p) * el) if np.isfinite(p) else np.nan
        sg.take = bool(np.isfinite(sg.ev_bp) and sg.ev_bp > self.models.ev_min_bp)
        sg.reason = "ev_ok" if sg.take else "ev_below_threshold"


# ======================================================== risk + paper broker
@dataclass
class Position:
    id: str
    symbol: str
    strategy: str
    side: int
    signal_time: pd.Timestamp
    limit_px: float
    tp_bp: float
    sl_bp: float
    max_hold: int
    slip_bp: float
    contracts: int
    contract_value: float
    state: str = "pending"            # pending -> open -> closed / cancelled
    bars_waited: int = 0
    entry_px: float = np.nan
    entry_time: Optional[pd.Timestamp] = None
    bars_held: int = 0
    exit_px: float = np.nan
    exit_time: Optional[pd.Timestamp] = None
    exit_type: str = ""
    pnl_inr: float = 0.0
    net_ret: float = np.nan
    order_ids: dict = field(default_factory=dict)


class Risk:
    def __init__(self, state_path: Path):
        self.path = state_path
        self.equity = C.RISK.capital_inr
        self.day = None
        self.day_start = self.equity
        self.day_pnl = 0.0
        self.day_trades = 0
        if state_path.exists():
            d = json.loads(state_path.read_text())
            self.equity = d.get("equity", self.equity)

    def roll_day(self, t: pd.Timestamp) -> None:
        d = (t + IST).date()
        if d != self.day:
            self.day, self.day_start, self.day_pnl, self.day_trades = d, self.equity, 0.0, 0

    def can_open(self, positions: Dict[str, Position], sym: str) -> str:
        active = [p for p in positions.values() if p.state in ("pending", "open")]
        if self.day_pnl <= -C.RISK.daily_loss_limit * self.day_start:
            return "daily_loss_limit"
        if self.day_trades >= C.RISK.max_trades_per_day:
            return "max_trades_per_day"
        if len(active) >= C.RISK.max_concurrent:
            return "max_concurrent"
        if any(p.symbol == sym for p in active):
            return "symbol_busy"
        return ""

    def book(self, pnl: float) -> None:
        self.equity += pnl
        self.day_pnl += pnl
        self.path.write_text(json.dumps(dict(equity=self.equity, day=str(self.day), day_pnl=self.day_pnl)))


class PaperBroker:
    """Bar-by-bar fills with EXACTLY the phase-3 labelling rules."""

    def __init__(self, risk: Risk):
        self.risk = risk
        self.pos: Dict[str, Position] = {}
        self.closed: List[Position] = []
        self.th = C.COSTS.maker_through_bp / 1e4

    def submit(self, sg: Signal, cv: float) -> Optional[Position]:
        why = self.risk.can_open(self.pos, sg.symbol)
        if why:
            sg.take, sg.reason = False, why
            return None
        margin = self.risk.equity / C.RISK.max_concurrent
        notional_usd = margin * C.RISK.leverage / C.RISK.usd_inr
        n = int(np.floor(notional_usd / (sg.ref_px * cv)))
        if n < 1:
            sg.take, sg.reason = False, "below_min_contract"
            return None
        L = sg.ref_px * (1 - sg.side * C.MAKER_ENTRY_OFFSET_BP / 1e4)
        p = Position(uuid.uuid4().hex[:12], sg.symbol, sg.strategy, sg.side, sg.time, L, sg.tp_bp, sg.sl_bp,
                     sg.max_hold, sg.slip_bp, n, cv)
        self.pos[p.id] = p
        self.risk.day_trades += 1
        return p

    def on_bar(self, sym: str, t: pd.Timestamp, bar) -> None:
        o, h, l, c, v = bar.open, bar.high, bar.low, bar.close, bar.volume
        for p in list(self.pos.values()):
            if p.symbol != sym or t <= p.signal_time:
                continue
            sd = p.side
            if p.state == "pending":
                p.bars_waited += 1
                hit = (l <= p.limit_px * (1 - self.th)) if sd > 0 else (h >= p.limit_px * (1 + self.th))
                if hit and v > 0:
                    p.state, p.entry_px, p.entry_time = "open", p.limit_px, t
                    self._set_barriers(p)
                    stop_now = (l <= p.sl_px) if sd > 0 else (h >= p.sl_px)
                    if stop_now:                                   # pessimistic, as in phase 3
                        self._exit(p, t, p.sl_px, "sl")
                elif p.bars_waited >= C.MAKER_ENTRY_TTL_MIN:
                    p.state = "cancelled"
                    self.risk.day_trades -= 1                      # an unfilled order is not a trade
                    del self.pos[p.id]
                continue
            if p.state == "open" and t > p.entry_time:
                p.bars_held += 1
                tp_hit = (h >= p.tp_px * (1 + self.th)) if sd > 0 else (l <= p.tp_px * (1 - self.th))
                sl_hit = (l <= p.sl_px) if sd > 0 else (h >= p.sl_px)
                if sl_hit:
                    px = min(p.sl_px, o) if sd > 0 else max(p.sl_px, o)
                    self._exit(p, t, px, "sl")
                elif tp_hit:
                    self._exit(p, t, p.tp_px, "tp")
                elif p.bars_held >= p.max_hold:
                    self._exit(p, t, c, "time")

    def _set_barriers(self, p: Position) -> None:
        p.tp_px = p.entry_px * (1 + p.side * p.tp_bp / 1e4)
        p.sl_px = p.entry_px * (1 - p.side * p.sl_bp / 1e4)

    def _exit(self, p: Position, t, px: float, kind: str) -> None:
        taker = kind != "tp"
        if taker:
            px = px * (1 - p.side * p.slip_bp / 1e4)
        gross = p.side * (px - p.entry_px) / p.entry_px
        fee = C.COSTS.fee_rate(True) + (C.COSTS.fee_rate(False) if taker else C.COSTS.fee_rate(True))
        p.net_ret = gross - fee
        notional_inr = p.contracts * p.entry_px * p.contract_value * C.RISK.usd_inr
        p.pnl_inr = notional_inr * p.net_ret
        p.exit_px, p.exit_time, p.exit_type, p.state = px, t, kind, "closed"
        self.risk.book(p.pnl_inr)
        self.closed.append(p)
        del self.pos[p.id]
        _append_csv(OUT / "trades.csv", dict(
            id=p.id, symbol=p.symbol, strategy=p.strategy, side=p.side, signal_time=p.signal_time,
            entry_time=p.entry_time, entry_px=p.entry_px, exit_time=t, exit_px=px, exit_type=kind,
            hold_min=p.bars_held if kind != "sl" or p.bars_held else 1, contracts=p.contracts,
            net_ret_bp=1e4 * p.net_ret, pnl_inr=p.pnl_inr, equity=self.risk.equity))
        log.info("CLOSE %s %s %s %s @%.6g net %.1fbp pnl Rs%.2f equity Rs%.2f", p.symbol, p.strategy,
                 "LONG" if p.side > 0 else "SHORT", kind, px, 1e4 * p.net_ret, p.pnl_inr, self.risk.equity)


# ======================================================== live broker
class LiveBroker(PaperBroker):
    """Real orders. Same risk rules; fills come from the exchange, not from bars."""

    def __init__(self, risk: Risk, client):
        super().__init__(risk)
        self.client = client
        u = pd.read_csv(C.UNIVERSE_CSV)
        self.pid = dict(zip(u.symbol, u.id))
        self.lev_ok: Dict[str, bool] = {}

    def _req(self, method, path, body=None, params=None):
        import requests  # noqa: F401
        payload = json.dumps(body, separators=(",", ":")) if body else ""
        qs = ("?" + "&".join(f"{k}={v}" for k, v in (params or {}).items())) if params else ""
        hdr = self.client._sign(method, path, qs, payload)
        hdr["Content-Type"] = "application/json"
        r = self.client.session.request(method, self.client.base_url + path + qs, data=payload or None,
                                        headers=hdr, timeout=10)
        with open(OUT / "orders.log", "a", encoding="utf-8") as fh:
            fh.write(f"{pd.Timestamp.utcnow().isoformat()} {method} {path}{qs} {payload} -> {r.status_code} {r.text[:400]}\n")
        r.raise_for_status()
        return r.json()

    def _ensure_leverage(self, sym: str) -> bool:
        if sym in self.lev_ok:
            return self.lev_ok[sym]
        try:   # VERIFY path against docs.delta.exchange for your account
            self._req("POST", f"/v2/products/{self.pid[sym]}/orders/leverage", {"leverage": str(int(C.RISK.leverage))})
            self.lev_ok[sym] = True
        except Exception as exc:                                     # noqa: BLE001
            log.error("could not set %gx leverage on %s (%s); symbol disabled", C.RISK.leverage, sym, exc)
            self.lev_ok[sym] = False
        return self.lev_ok[sym]

    def submit(self, sg: Signal, cv: float) -> Optional[Position]:
        if not self._ensure_leverage(sg.symbol):
            sg.take, sg.reason = False, "leverage_not_set"
            return None
        p = super().submit(sg, cv)
        if p is None:
            return None
        body = dict(product_id=int(self.pid[p.symbol]), size=p.contracts, side="buy" if p.side > 0 else "sell",
                    order_type="limit_order", limit_price=f"{p.limit_px:.10g}", post_only=True,
                    time_in_force="gtc", client_order_id=f"e{p.id}")
        try:
            r = self._req("POST", "/v2/orders", body)
            p.order_ids["entry"] = r["result"]["id"]
        except Exception as exc:                                     # noqa: BLE001
            log.error("entry rejected %s: %s", p.symbol, exc)
            del self.pos[p.id]
            self.risk.day_trades -= 1
            return None
        return p

    def poll(self, now: pd.Timestamp, last_px: Dict[str, float]) -> None:
        for p in list(self.pos.values()):
            pid = int(self.pid[p.symbol])
            try:
                if p.state == "pending":
                    o = self._req("GET", f"/v2/orders/{p.order_ids['entry']}")["result"]
                    filled = int(o["size"]) - int(o.get("unfilled_size", 0))
                    age = (now - p.signal_time) / pd.Timedelta(minutes=1)
                    if filled > 0 and o["state"] in ("closed",) or (filled > 0 and age >= C.MAKER_ENTRY_TTL_MIN):
                        if o["state"] == "open":
                            self._req("DELETE", "/v2/orders", dict(id=o["id"], product_id=pid))
                        p.contracts = filled
                        p.state, p.entry_px, p.entry_time = "open", float(o.get("average_fill_price") or p.limit_px), now
                        self._set_barriers(p)
                        self._place_exits(p, pid)
                    elif age >= C.MAKER_ENTRY_TTL_MIN:
                        self._req("DELETE", "/v2/orders", dict(id=o["id"], product_id=pid))
                        p.state = "cancelled"
                        self.risk.day_trades -= 1
                        del self.pos[p.id]
                elif p.state == "open":
                    pos = self._req("GET", "/v2/positions", params=dict(product_id=pid))["result"]
                    size = int(pos.get("size", 0)) if isinstance(pos, dict) else 0
                    held = (now - p.entry_time) / pd.Timedelta(minutes=1)
                    if size == 0:
                        self._cancel_exits(p, pid)
                        tp_state = self._req("GET", f"/v2/orders/{p.order_ids['tp']}")["result"]["state"]
                        kind = "tp" if tp_state == "closed" else "sl"
                        self._exit(p, now, p.tp_px if kind == "tp" else p.sl_px, kind)
                    elif held >= p.max_hold:
                        self._cancel_exits(p, pid)
                        self._req("POST", "/v2/orders", dict(product_id=pid, size=abs(size),
                                                             side="sell" if p.side > 0 else "buy",
                                                             order_type="market_order", reduce_only=True))
                        self._exit(p, now, last_px.get(p.symbol, p.entry_px), "time")
            except Exception as exc:                                 # noqa: BLE001
                log.error("poll %s %s: %s", p.symbol, p.state, exc)

    def _place_exits(self, p: Position, pid: int) -> None:
        close_side = "sell" if p.side > 0 else "buy"
        sl = self._req("POST", "/v2/orders", dict(product_id=pid, size=p.contracts, side=close_side,
                                                  order_type="market_order", stop_order_type="stop_loss_order",
                                                  stop_price=f"{p.sl_px:.10g}", reduce_only=True))
        p.order_ids["sl"] = sl["result"]["id"]
        tp = self._req("POST", "/v2/orders", dict(product_id=pid, size=p.contracts, side=close_side,
                                                  order_type="limit_order", limit_price=f"{p.tp_px:.10g}",
                                                  post_only=True, reduce_only=True, time_in_force="gtc"))
        p.order_ids["tp"] = tp["result"]["id"]

    def _cancel_exits(self, p: Position, pid: int) -> None:
        for k in ("tp", "sl"):
            if k in p.order_ids:
                try:
                    self._req("DELETE", "/v2/orders", dict(id=p.order_ids[k], product_id=pid))
                except Exception:                                    # noqa: BLE001
                    pass     # already filled or cancelled


def _append_csv(path: Path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def log_decision(sg: Signal) -> None:
    d = dict(time=sg.time, symbol=sg.symbol, strategy=sg.strategy, side=sg.side, ref_px=sg.ref_px,
             tp_bp=round(sg.tp_bp, 2), sl_bp=round(sg.sl_bp, 2), p=sg.p, ev_bp=sg.ev_bp, take=sg.take,
             reason=sg.reason)
    d.update({k: round(v, 4) for k, v in sg.probs.items()})
    _append_csv(OUT / "decisions.csv", d)


# ======================================================== schedulers
def run(cmd: List[str]) -> int:
    log.info("RUN %s", " ".join(cmd))
    return subprocess.call([sys.executable] + cmd, cwd=C.ROOT)


def monitored_symbols(min_tradeable_pct: float = 5.0) -> List[str]:
    s = C.P1_DIR / "summary.csv"
    if s.exists():
        d = pd.read_csv(s)
        syms = d.loc[d.tradeable_pct >= min_tradeable_pct, "symbol"].tolist()
    else:
        syms = list_symbols()
    return sorted(set(syms) | {C.MARKET_SYMBOL})


def retrain_fast() -> int:
    syms = ",".join(monitored_symbols())
    for cmd in (["phase1_features.py", "--symbols", syms, "--skip-check"], ["phase2_regimes.py"],
                ["phase3_signals.py", "--null-reps", "0"], ["phase4_ml.py", "--mode", "fast"]):
        if run(cmd) != 0:
            log.error("fast retrain step failed: %s", cmd[0])
            return 1
    return 0


def retrain_daily(loop: bool, at_utc_hour: int = 0, at_minute: int = 10) -> int:
    while True:
        if loop:
            now = pd.Timestamp.utcnow()
            nxt = now.normalize() + pd.Timedelta(hours=at_utc_hour, minutes=at_minute)
            if nxt <= now:
                nxt += pd.Timedelta(days=1)
            log.info("daily retrain sleeping until %s UTC", nxt)
            time.sleep(max(1.0, (nxt - now).total_seconds()))
        for cmd in (["phase1_features.py"], ["phase2_regimes.py"], ["phase3_signals.py", "--null-reps", "5"],
                    ["phase4_ml.py", "--mode", "full"]):
            if run(cmd) != 0:
                log.error("daily step failed: %s", cmd[0])
                break
        mr = MarketRegime()
        mr.fit(read_ohlcv(C.MARKET_SYMBOL), pd.Timestamp.utcnow().floor("D"))
        log.info("daily retrain complete; HMM refit for %s", mr.fitted_day)
        if not loop:
            return 0


def trade(live: bool, override: bool) -> int:
    from delta_client import DeltaRestClient
    from dotenv import load_dotenv
    load_dotenv(C.ROOT / ".env")
    client = DeltaRestClient(os.getenv("DELTA_BASE_URL", "https://api.india.delta.exchange"),
                             os.getenv("DELTA_API_KEY"), os.getenv("DELTA_API_SECRET"))
    models = Models()
    if live:
        verdict = models.validation.get("verdict")
        if verdict != "PASS" and not override:
            log.error("REFUSING LIVE: phase 5 verdict is %r, not PASS. The strategy has not shown an "
                      "out-of-sample edge. Paper trade instead.", verdict)
            return 2
        if os.getenv("DELTA_LIVE_CONFIRM") != "YES":
            log.error("REFUSING LIVE: set DELTA_LIVE_CONFIRM=YES to acknowledge real-money trading.")
            return 2
        if not client.authenticated:
            log.error("REFUSING LIVE: API key/secret missing in .env")
            return 2
    syms = monitored_symbols()
    data = MarketData(syms, client=client)
    regime = MarketRegime()
    if regime.model is None:
        regime.fit(data.frames[C.MARKET_SYMBOL], pd.Timestamp.utcnow().floor("D"))
    engine = Engine(data, regime, models)
    risk = Risk(OUT / "state.json")
    broker = LiveBroker(risk, client) if live else PaperBroker(risk)
    log.info("TRADER START mode=%s symbols=%d model=%s ev_min=%.1fbp equity=Rs%.2f",
             "LIVE" if live else "PAPER", len(syms), models.choice, models.ev_min_bp, risk.equity)
    fast_proc: Optional[subprocess.Popen] = None
    last_fast = None
    while True:
        now = pd.Timestamp.utcnow()
        time.sleep(max(0.0, 63 - now.second - now.microsecond / 1e6) % 60)   # ~3s after each minute
        now = pd.Timestamp.utcnow()
        t = now.floor("min") - pd.Timedelta(minutes=1)                       # last complete bar
        try:
            data.update(int(now.timestamp()))
            risk.roll_day(t)
            for s in syms:
                f = data.frames[s]
                if len(f) and f.index[-1] == t and not live:
                    broker.on_bar(s, t, f.iloc[-1])
            if live:
                broker.poll(now, {s: float(data.frames[s]["close"].iloc[-1]) for s in syms if len(data.frames[s])})
            models.reload()
            for sg in engine.step(t):
                if sg.take:
                    broker.submit(sg, engine.cv[sg.symbol])
                log_decision(sg)
                if sg.take:
                    log.info("ENTRY %s %s %s p=%.3f EV=%.1fbp", sg.symbol, sg.strategy,
                             "LONG" if sg.side > 0 else "SHORT", sg.p, sg.ev_bp)
        except Exception as exc:                                              # noqa: BLE001
            log.exception("loop error: %s", exc)
        # 4-hourly fast retrain in a subprocess (non-blocking)
        slot = now.floor(f"{C.WF.fast_retrain_hours}h")
        if slot != last_fast and (fast_proc is None or fast_proc.poll() is not None):
            last_fast = slot
            fast_proc = subprocess.Popen([sys.executable, "phase6_live.py", "retrain-fast"], cwd=C.ROOT)
            log.info("launched 4h fast retrain (pid %d)", fast_proc.pid)


def replay(start: str, days: float) -> int:
    """Run the live engine + paper broker minute by minute over stored history."""
    syms = monitored_symbols()
    data = MarketData(syms, replay=True)
    full = {s: f.copy() for s, f in data.frames.items()}
    models = Models()
    regime = MarketRegime()
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = t0 + pd.Timedelta(days=days)
    regime.fit(full[C.MARKET_SYMBOL], t0.floor("D"), save=False)
    engine = Engine(data, regime, models)
    for p in (OUT / "replay_trades.csv", OUT / "replay_decisions.csv"):
        p.unlink(missing_ok=True)
    risk = Risk(OUT / "replay_state.json")
    risk.equity = C.RISK.capital_inr
    broker = PaperBroker(risk)
    global _append_csv
    _orig = _append_csv

    def _redirect(path, row):
        _orig(path.with_name("replay_" + path.name) if path.parent == OUT else path, row)
    _append_csv = _redirect
    n = 0
    tic = time.time()
    for t in pd.date_range(t0, t1, freq="1min", tz="UTC"):
        if t.floor("D") != regime.fitted_day:
            regime.fit(full[C.MARKET_SYMBOL], t.floor("D"), save=False)
        data.frames = {s: f.loc[:t] for s, f in full.items()}
        risk.roll_day(t)
        for s in syms:
            f = data.frames[s]
            if len(f) and f.index[-1] == t:
                broker.on_bar(s, t, f.iloc[-1])
        for sg in engine.step(t):
            if sg.take:
                broker.submit(sg, engine.cv[sg.symbol])
            log_decision(sg)
            n += 1
    _append_csv = _orig
    log.info("replay %s -> %s: %d signals, %d closed trades, equity Rs%.2f, %.1f min/s",
             t0, t1, n, len(broker.closed), risk.equity, (t1 - t0).total_seconds() / 60 / (time.time() - tic))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 6: live/paper trading and schedulers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trade")
    t.add_argument("--live", action="store_true")
    t.add_argument("--override-validation", action="store_true")
    sub.add_parser("retrain-fast")
    d = sub.add_parser("retrain-daily")
    d.add_argument("--loop", action="store_true")
    r = sub.add_parser("replay")
    r.add_argument("--start", required=True)
    r.add_argument("--days", type=float, default=1.0)
    a = ap.parse_args(argv)
    if a.cmd == "trade":
        return trade(a.live, a.override_validation)
    if a.cmd == "retrain-fast":
        return retrain_fast()
    if a.cmd == "retrain-daily":
        return retrain_daily(a.loop)
    return replay(a.start, a.days)


if __name__ == "__main__":
    sys.exit(main())
