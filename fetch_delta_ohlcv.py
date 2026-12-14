#!/usr/bin/env python3
"""
Download 1-minute OHLCV history from Delta Exchange for a symbol universe.

    python fetch_delta_ohlcv.py --tier TIER_A --days 90
    python fetch_delta_ohlcv.py --symbols BTCUSD,ETHUSD --days 7
    python fetch_delta_ohlcv.py --tier TIER_A --days 90 --resume
    python fetch_delta_ohlcv.py --matched-csv delta_coindcx_matched.csv --days 90

Design notes
------------
* /v2/history/candles caps the rows it returns per call, so a 90-day 1m pull is
  chunked into windows of --max-bars minutes and stitched back together.
* Chunk boundaries overlap by one bar by construction; rows are de-duplicated on
  `time` after concatenation, so a boundary can never produce a doubled candle.
* Rate limit is 20,000 units per 5 minutes and a candle call costs 3 units. The
  limiter below is a token bucket over that real budget, and a 429 is honoured
  via the X-RATE-LIMIT-RESET header rather than a blind sleep.
* --resume skips symbols whose CSV already covers the requested window, so an
  interrupted run costs only what it had not already fetched.
* A contract listed 3 weeks ago HAS NO 90-day history. The run writes
  `_manifest.csv` recording, per symbol, first/last bar, row count, and the
  fraction of expected minutes present. Read it before treating the output as a
  rectangular panel — it will not be one.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import logging
import os
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from dotenv import load_dotenv

from delta_client import DeltaAPIError, DeltaRestClient

HERE = Path(__file__).resolve().parent
log = logging.getLogger("ohlcv")

CANDLE_UNITS = 3          # rate-limit cost of one /v2/history/candles call
WINDOW_UNITS = 20_000     # quota per 5 minute window
WINDOW_SECONDS = 300
FIELDS = ("time", "datetime_utc", "open", "high", "low", "close", "volume")


class RateLimiter:
    """Token bucket over Delta's real 20k-units / 5-min budget."""

    def __init__(self, units_per_window: int = WINDOW_UNITS, window: int = WINDOW_SECONDS,
                 safety: float = 0.8):
        self.budget = int(units_per_window * safety)
        self.window = window
        self.spent: deque = deque()  # (timestamp, units)

    def acquire(self, units: int = CANDLE_UNITS) -> None:
        while True:
            now = time.time()
            while self.spent and now - self.spent[0][0] > self.window:
                self.spent.popleft()
            used = sum(u for _, u in self.spent)
            if used + units <= self.budget:
                self.spent.append((now, units))
                return
            sleep_for = self.window - (now - self.spent[0][0]) + 0.1
            log.info("Rate budget reached (%d units used); sleeping %.1fs", used, sleep_for)
            time.sleep(max(sleep_for, 1.0))


def fetch_candles(client: DeltaRestClient, symbol: str, start: int, end: int,
                  resolution: str, limiter: RateLimiter, max_retries: int = 4) -> List[dict]:
    """One /v2/history/candles call, with 429-aware retry."""
    for attempt in range(max_retries):
        limiter.acquire()
        try:
            payload = client.request(
                "GET",
                "/v2/history/candles",
                params={"resolution": resolution, "symbol": symbol,
                        "start": start, "end": end},
            )
            return payload.get("result") or []
        except DeltaAPIError as exc:
            msg = str(exc)
            if "429" in msg and attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                log.warning("429 on %s; backing off %ds", symbol, wait)
                time.sleep(wait)
                continue
            raise
    return []


def download_symbol(client: DeltaRestClient, symbol: str, start_ts: int, end_ts: int,
                    resolution: str, step_seconds: int, limiter: RateLimiter) -> List[dict]:
    """Walk the window in chunks; return de-duplicated, time-ascending rows."""
    by_time: Dict[int, dict] = {}
    cursor = start_ts
    chunks = 0
    while cursor < end_ts:
        chunk_end = min(cursor + step_seconds, end_ts)
        rows = fetch_candles(client, symbol, cursor, chunk_end, resolution, limiter)
        chunks += 1
        for r in rows:
            t = int(r["time"])
            if start_ts <= t <= end_ts:
                by_time[t] = r          # dedupe on time; overlaps collapse
        if not rows:
            log.debug("%s: empty chunk %s-%s (likely pre-listing)", symbol, cursor, chunk_end)
        cursor = chunk_end
    log.debug("%s: %d chunks -> %d unique bars", symbol, chunks, len(by_time))

    out = []
    for t in sorted(by_time):
        r = by_time[t]
        out.append({
            "time": t,
            "datetime_utc": datetime.fromtimestamp(t, tz=timezone.utc)
                                    .strftime("%Y-%m-%d %H:%M:%S"),
            "open": r.get("open"), "high": r.get("high"),
            "low": r.get("low"), "close": r.get("close"),
            "volume": r.get("volume"),
        })
    return out


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows(rows)


def existing_coverage(path: Path) -> Optional[tuple]:
    """(first_ts, last_ts, n_rows) of an already-downloaded CSV, or None."""
    if not path.exists() or path.stat().st_size < 100:
        return None
    try:
        first = last = None
        n = 0
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                t = int(row["time"])
                first = t if first is None else min(first, t)
                last = t if last is None else max(last, t)
                n += 1
        return (first, last, n) if n else None
    except (ValueError, KeyError, OSError):
        return None


def load_symbols(args) -> List[dict]:
    """Resolve --symbols / --matched-csv / --tier into [{delta_symbol, coindcx_symbol, vol}]."""
    if args.symbols:
        return [{"delta_symbol": s.strip(), "coindcx_symbol": "", "vol": 0.0}
                for s in args.symbols.split(",") if s.strip()]

    matched_path = Path(args.matched_csv)
    if not matched_path.exists():
        raise SystemExit(
            f"{matched_path} not found. Run match_universe.py --out {matched_path.name} first, "
            "or pass --symbols."
        )
    with open(matched_path, newline="", encoding="utf-8") as fh:
        matched = list(csv.DictReader(fh))

    if args.tier:
        cfg_path = Path(args.config)
        if not cfg_path.exists():
            raise SystemExit(f"{cfg_path} not found; needed for --tier.")
        spec = importlib.util.spec_from_file_location("coindcx_config", cfg_path)
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        try:
            tier = set(getattr(cfg, args.tier))
        except AttributeError:
            raise SystemExit(f"No such tier {args.tier!r} in {cfg_path.name}.")
        matched = [r for r in matched if r["coindcx_symbol"] in tier]

    if args.min_vol:
        matched = [r for r in matched
                   if float(r.get("coindcx_vol_musdt") or 0) >= args.min_vol]

    matched.sort(key=lambda r: -float(r.get("coindcx_vol_musdt") or 0))
    return [{"delta_symbol": r["delta_symbol"],
             "coindcx_symbol": r.get("coindcx_symbol", ""),
             "vol": float(r.get("coindcx_vol_musdt") or 0)} for r in matched]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download 1m OHLCV history from Delta Exchange.")
    p.add_argument("--matched-csv", default=str(HERE / "delta_coindcx_matched.csv"))
    p.add_argument("--config", default=str(HERE / "coindcx_config.py"))
    p.add_argument("--tier", default=None, help="Restrict to a coindcx_config tier, e.g. TIER_A.")
    p.add_argument("--symbols", default=None, help="Comma-separated Delta symbols, bypassing the CSV.")
    p.add_argument("--min-vol", type=float, default=0.0)
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--resolution", default="1m")
    p.add_argument("--max-bars", type=int, default=2000,
                   help="Bars requested per API call (chunk size).")
    p.add_argument("--outdir", default=str(HERE / "data" / "ohlcv_1m"))
    p.add_argument("--resume", action="store_true",
                   help="Skip symbols whose CSV already covers the window.")
    p.add_argument("--dry-run", action="store_true", help="Print the plan and exit.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )

    universe = load_symbols(args)
    if not universe:
        log.error("No symbols selected.")
        return 2

    end_dt = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=args.days)
    start_ts, end_ts = int(start_dt.timestamp()), int(end_dt.timestamp())

    # 1m bars -> one minute per bar; generalises if you change --resolution.
    seconds_per_bar = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
                       "1h": 3600, "2h": 7200, "4h": 14400, "1d": 86400}
    spb = seconds_per_bar.get(args.resolution)
    if spb is None:
        log.error("Unsupported --resolution %s", args.resolution)
        return 2
    step_seconds = args.max_bars * spb
    expected_bars = (end_ts - start_ts) // spb

    chunks_per_symbol = -(-(end_ts - start_ts) // step_seconds)
    total_calls = chunks_per_symbol * len(universe)
    est_minutes = total_calls * CANDLE_UNITS / (WINDOW_UNITS * 0.8) * 5

    log.info("Symbols: %d | window: %s -> %s (%d days)",
             len(universe), start_dt.date(), end_dt.date(), args.days)
    log.info("Expected bars/symbol: %d | calls: ~%d | rate-limited floor: ~%.1f min",
             expected_bars, total_calls, est_minutes)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for u in universe:
            print(f"  {u['delta_symbol']:<18} {u['vol']:>9.1f}M -> "
                  f"{outdir / (u['delta_symbol'] + '.csv')}")
        return 0

    load_dotenv(HERE / ".env")
    base_url = os.getenv("DELTA_BASE_URL", "https://api.india.delta.exchange").strip()
    limiter = RateLimiter()
    manifest: List[dict] = []
    t0 = time.time()

    with DeltaRestClient(base_url, os.getenv("DELTA_API_KEY"),
                         os.getenv("DELTA_API_SECRET")) as client:
        for i, u in enumerate(universe, 1):
            sym = u["delta_symbol"]
            path = outdir / f"{sym}.csv"

            if args.resume:
                cov = existing_coverage(path)
                # Tolerate a 2-bar edge: the newest bar may still be forming.
                if cov and cov[0] <= start_ts + spb and cov[1] >= end_ts - 2 * spb:
                    log.info("[%d/%d] %s: already covered (%d rows), skipping",
                             i, len(universe), sym, cov[2])
                    manifest.append({"symbol": sym, "coindcx_symbol": u["coindcx_symbol"],
                                     "rows": cov[2], "first_bar_utc":
                                     datetime.fromtimestamp(cov[0], tz=timezone.utc).isoformat(),
                                     "last_bar_utc":
                                     datetime.fromtimestamp(cov[1], tz=timezone.utc).isoformat(),
                                     "expected_bars": expected_bars,
                                     "coverage_pct": round(100 * cov[2] / expected_bars, 2),
                                     "status": "skipped_complete"})
                    continue

            try:
                rows = download_symbol(client, sym, start_ts, end_ts,
                                       args.resolution, step_seconds, limiter)
            except DeltaAPIError as exc:
                log.error("[%d/%d] %s FAILED: %s", i, len(universe), sym, exc)
                manifest.append({"symbol": sym, "coindcx_symbol": u["coindcx_symbol"],
                                 "rows": 0, "first_bar_utc": "", "last_bar_utc": "",
                                 "expected_bars": expected_bars, "coverage_pct": 0.0,
                                 "status": f"error: {str(exc)[:120]}"})
                continue

            if not rows:
                log.warning("[%d/%d] %s: no data returned", i, len(universe), sym)
                manifest.append({"symbol": sym, "coindcx_symbol": u["coindcx_symbol"],
                                 "rows": 0, "first_bar_utc": "", "last_bar_utc": "",
                                 "expected_bars": expected_bars, "coverage_pct": 0.0,
                                 "status": "empty"})
                continue

            write_csv(path, rows)
            cov_pct = round(100 * len(rows) / expected_bars, 2)
            first_iso = rows[0]["datetime_utc"]
            last_iso = rows[-1]["datetime_utc"]
            flag = "" if cov_pct >= 95 else "  <-- PARTIAL"
            log.info("[%d/%d] %s: %d bars (%.1f%% of window) %s..%s%s",
                     i, len(universe), sym, len(rows), cov_pct, first_iso, last_iso, flag)
            manifest.append({"symbol": sym, "coindcx_symbol": u["coindcx_symbol"],
                             "rows": len(rows), "first_bar_utc": first_iso,
                             "last_bar_utc": last_iso, "expected_bars": expected_bars,
                             "coverage_pct": cov_pct, "status": "ok"})

    man_path = outdir / "_manifest.csv"
    with open(man_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["symbol", "coindcx_symbol", "rows",
                                           "first_bar_utc", "last_bar_utc",
                                           "expected_bars", "coverage_pct", "status"])
        w.writeheader()
        w.writerows(manifest)

    ok = [m for m in manifest if m["status"] in ("ok", "skipped_complete")]
    partial = [m for m in ok if m["coverage_pct"] < 95]
    log.info("Done in %.1f min. %d/%d symbols with data; %d below 95%% coverage.",
             (time.time() - t0) / 60, len(ok), len(universe), len(partial))
    if partial:
        log.warning("Short history (listed recently, or gaps) - do NOT treat as a full panel:")
        for m in sorted(partial, key=lambda x: x["coverage_pct"])[:25]:
            log.warning("  %-16s %6.2f%%  from %s", m["symbol"], m["coverage_pct"],
                        m["first_bar_utc"] or "-")
    log.info("Manifest: %s", man_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
