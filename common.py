"""Shared helpers: IO, logging, sessions, cost model, timing."""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

import config as C


def get_logger(name: str, logfile: Optional[Path] = None) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if logfile:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    log.propagate = False
    return log


@contextmanager
def timed(log: logging.Logger, what: str):
    t0 = time.time()
    yield
    log.info("%s done in %.1fs", what, time.time() - t0)


# ------------------------------------------------------------------ universe
def list_symbols(data_dir: Path = C.DATA_DIR) -> List[str]:
    return sorted(p.stem for p in data_dir.glob("*USD.csv"))


def contract_values(universe_csv: Path = C.UNIVERSE_CSV) -> Dict[str, float]:
    """symbol -> contract_value (underlying units per contract)."""
    if not universe_csv.exists():
        raise SystemExit(f"{universe_csv} missing; run fetch_delta_futures.py --format csv "
                         f"--out universe.csv first.")
    u = pd.read_csv(universe_csv)
    return dict(zip(u["symbol"], u["contract_value"].astype(float)))


def read_ohlcv(symbol: str, data_dir: Path = C.DATA_DIR) -> pd.DataFrame:
    # on_bad_lines + dropna: the live trader appends to these files while the
    # retrain jobs read them, so a half-written last line must be tolerated.
    d = pd.read_csv(data_dir / f"{symbol}.csv",
                    usecols=["time", "open", "high", "low", "close", "volume"],
                    on_bad_lines="skip")
    d = d.dropna().astype({"time": np.int64})
    d = d.drop_duplicates("time").sort_values("time")
    d.index = pd.to_datetime(d["time"], unit="s", utc=True)
    return d.drop(columns="time")


# ------------------------------------------------------------------ sessions
def session_code(index: pd.DatetimeIndex) -> np.ndarray:
    h = index.hour
    out = np.zeros(len(index), dtype=np.int8)
    for name, (a, b) in C.SESSIONS.items():
        out[(h >= a) & (h < b)] = C.SESSION_CODES[name]
    return out


SESSION_NAMES = {v: k for k, v in C.SESSION_CODES.items()}


# ---------------------------------------------------------------------- IO
def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp)
    os.replace(tmp, path)          # atomic: a reader never sees a half file


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return str(o)


# ------------------------------------------------------------------- costs
def taker_slippage_bp(order_notional_usd: np.ndarray, adv_usd_24h: np.ndarray,
                      avg_1m_notional_usd: np.ndarray, costs: C.Costs = C.COSTS) -> np.ndarray:
    """Half spread by liquidity bucket + square-root impact, capped."""
    adv = np.asarray(adv_usd_24h, dtype=float)
    hs = np.full(adv.shape, costs.half_spread_bp_by_adv[-1][1])
    for thr, bp in reversed(costs.half_spread_bp_by_adv):
        hs = np.where(adv >= thr, bp, hs)
    denom = np.maximum(np.asarray(avg_1m_notional_usd, dtype=float), 1.0)
    impact = costs.impact_coef_bp * np.sqrt(np.asarray(order_notional_usd, dtype=float) / denom)
    return hs + np.minimum(impact, costs.impact_cap_bp)


def notional_usd_per_trade(equity_inr: float, risk: C.Risk = C.RISK) -> float:
    """Notional for one position given current equity, fixed leverage, concurrency."""
    return equity_inr * risk.leverage / risk.max_concurrent / risk.usd_inr
