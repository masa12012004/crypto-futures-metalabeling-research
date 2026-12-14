"""
Central configuration for the 6-phase Delta Exchange short-horizon strategy.

Every phase imports from here, so a parameter changed in this file changes it
everywhere (backtest and live agree by construction). Values marked VERIFY are
assumptions you should confirm against your own account before going live.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "ohlcv_1m"
UNIVERSE_CSV = ROOT / "universe.csv"            # from fetch_delta_futures.py

# One results folder per phase, named after the phase.
P1_DIR = ROOT / "phase1_features"
P2_DIR = ROOT / "phase2_regimes"
P3_DIR = ROOT / "phase3_signals"
P4_DIR = ROOT / "phase4_models"
P5_DIR = ROOT / "phase5_backtest"
P6_DIR = ROOT / "phase6_live"

MARKET_SYMBOL = "BTCUSD"                         # market factor / regime anchor
BARS_PER_DAY = 1440


# --------------------------------------------------------------------- costs
@dataclass(frozen=True)
class Costs:
    # Delta Exchange India futures, fee on notional; 18% GST on the fee.
    # Source: delta.exchange support article 80001177864 (checked 2026-09-29).
    taker_fee: float = 0.0005
    maker_fee: float = 0.0002
    gst: float = 0.18

    # Taker slippage = half-spread proxy by liquidity bucket + square-root impact.
    # OHLCV cannot measure the spread, so these are deliberately conservative.
    half_spread_bp_by_adv: Tuple[Tuple[float, float], ...] = (
        (50e6, 0.5),     # trailing 24h ADV >= $50M  -> 0.5 bp
        (5e6, 2.0),      # >= $5M                   -> 2 bp
        (0.0, 5.0),      # below                    -> 5 bp
    )
    impact_coef_bp: float = 8.0      # bp * sqrt(order_notional / avg 1m notional)
    impact_cap_bp: float = 25.0

    # A resting maker order is only counted as filled if price trades THROUGH
    # the limit by this much. Touching the level is not enough: you are
    # probably not first in the queue. This is the main defence against
    # optimistic maker-fill backtests.
    maker_through_bp: float = 1.0

    def fee_rate(self, maker: bool) -> float:
        return (self.maker_fee if maker else self.taker_fee) * (1.0 + self.gst)

    def half_spread_bp(self, adv_usd: float) -> float:
        for thr, bp in self.half_spread_bp_by_adv:
            if adv_usd >= thr:
                return bp
        return self.half_spread_bp_by_adv[-1][1]


# ---------------------------------------------------------------------- risk
@dataclass(frozen=True)
class Risk:
    capital_inr: float = 10_000.0
    leverage: float = 10.0                  # fixed, per the brief
    usd_inr: float = 88.0                   # VERIFY; only used for contract rounding
    max_concurrent: int = 2                 # positions open at once
    daily_loss_limit: float = 0.05          # stop trading for the day at -5% equity
    max_trades_per_day: int = 60
    maintenance_margin: float = 0.005       # VERIFY per product
    compound: bool = True                   # size off current equity, not initial

    @property
    def max_notional_inr(self) -> float:
        return self.capital_inr * self.leverage


# ------------------------------------------------------------------ universe
@dataclass(frozen=True)
class UniverseFilter:
    # Evaluated at every minute on TRAILING data only. A symbol that fails is
    # simply not traded at that minute; nothing is removed globally, so no
    # look-ahead is baked into the universe.
    min_adv_usd_24h: float = 750_000.0
    max_stale_frac_24h: float = 0.40        # max share of zero-volume bars, trailing 24h
    min_history_bars: int = 2 * BARS_PER_DAY


# --------------------------------------------------------------- walk-forward
@dataclass(frozen=True)
class WalkForward:
    burn_in_days: int = 21                  # no predictions before this much history
    fast_retrain_hours: int = 4             # LightGBM / XGBoost / small GRU hybrid
    fast_window_days: int = 14              # trailing sample for the fast models
    full_retrain_hours: int = 24            # full DL stack + Optuna, all history
    embargo_minutes: int = 30               # gap between train label end and use
    optuna_trials_full: int = 25
    seq_len: int = 60                       # bars of history fed to LSTM/GRU
    dl_epochs_fast: int = 3
    dl_epochs_full: int = 8
    dl_batch: int = 256
    random_seed: int = 7


# ------------------------------------------------------------------ sessions
# UTC hour ranges. IST = UTC + 5:30.
SESSIONS: Dict[str, Tuple[int, int]] = {
    "asia": (0, 7),        # 05:30-12:30 IST
    "europe": (7, 13),     # 12:30-18:30 IST
    "us": (13, 21),        # 18:30-02:30 IST
    "late": (21, 24),      # 02:30-05:30 IST
}
SESSION_CODES = {name: i for i, name in enumerate(SESSIONS)}

FUNDING_INTERVAL_HOURS = 8               # Delta docs: 28800s


# ---------------------------------------------------------------- strategies
@dataclass(frozen=True)
class Barrier:
    """Triple barrier in units of trailing 15-minute volatility (sigma_15)."""
    tp_sigma: float
    sl_sigma: float
    max_hold_min: int
    min_tp_bp: float = 12.0      # never target less than ~round-trip cost
    max_sl_bp: float = 150.0     # hard cap on the stop, in bp of price


STRATEGY_BARRIERS: Dict[str, Barrier] = {
    # Short-horizon mean reversion: small target, wider stop, short clock.
    "xs_fade_gainers":   Barrier(tp_sigma=0.8, sl_sigma=1.6, max_hold_min=15),
    "xs_bounce_losers":  Barrier(tp_sigma=0.8, sl_sigma=1.6, max_hold_min=15),
    "vwap_reversion":    Barrier(tp_sigma=0.7, sl_sigma=1.4, max_hold_min=12),
    "ou_residual":       Barrier(tp_sigma=0.7, sl_sigma=1.4, max_hold_min=15),
    "skew_reversal":     Barrier(tp_sigma=0.8, sl_sigma=1.6, max_hold_min=15),
    # Trend / breakout: the "longer hold" bucket the brief allows.
    "trend_breakout":    Barrier(tp_sigma=2.0, sl_sigma=1.2, max_hold_min=90),
    "session_orb":       Barrier(tp_sigma=1.5, sl_sigma=1.0, max_hold_min=60),
}

# Execution style used to label trades and in the backtest.
#   "maker_entry": post-only limit entry, maker TP, taker SL/time exit
#   "taker":       market in, market out (worst case)
EXECUTION_MODE = "maker_entry"
MAKER_ENTRY_OFFSET_BP = 2.0      # rest the entry this far inside the signal price
MAKER_ENTRY_TTL_MIN = 3          # cancel an unfilled entry after this many bars
SIGNAL_COOLDOWN_MIN = 10         # per symbol per strategy


COSTS = Costs()
RISK = Risk()
UNIVERSE = UniverseFilter()
WF = WalkForward()
