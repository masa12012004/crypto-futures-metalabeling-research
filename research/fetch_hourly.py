#!/usr/bin/env python3
"""Fetch 1h OHLCV + 1h funding-rate candles for every live Delta perp, as far back as START.

Public endpoint, no keys needed. Output: data/ohlcv_1h/<SYM>.csv, data/funding_1h/<SYM>.csv
"""
import csv, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://api.india.delta.exchange"
START = 1717200000            # 2024-06-01 00:00 UTC
END = int(time.time()) // 3600 * 3600
CHUNK = 2000 * 3600
lock = threading.Lock(); stamps = []

def throttle():                # <= 45 calls / second-ish window of 10s -> stays far below 20k units / 5 min
    while True:
        with lock:
            now = time.time()
            while stamps and now - stamps[0] > 10: stamps.pop(0)
            if len(stamps) < 90:
                stamps.append(now); return
        time.sleep(0.2)

def candles(sess, symbol, s, e):
    for attempt in range(6):
        throttle()
        try:
            r = sess.get(BASE + "/v2/history/candles",
                         params=dict(symbol=symbol, resolution="1h", start=s, end=e), timeout=30)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("X-RATE-LIMIT-RESET", 5000)) / 1000 + 1); continue
            r.raise_for_status()
            return r.json().get("result") or []
        except Exception as ex:
            time.sleep(1.5 * (attempt + 1)); err = ex
    raise RuntimeError(f"{symbol}: {err}")

def pull(symbol, launch):
    sess = requests.Session(); out = {}
    for kind, prefix, cols in (("ohlcv_1h", "", ("open", "high", "low", "close", "volume")),
                               ("funding_1h", "FUNDING:", ("close",))):
        rows = {}; s = max(START, launch - 86400)
        while s < END:
            e = min(s + CHUNK, END)
            for c in candles(sess, prefix + symbol, s, e): rows[c["time"]] = c
            s = e
        d = ROOT / "data" / kind; d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{symbol}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(("time",) + cols)
            for t in sorted(rows): w.writerow([t] + [rows[t][c] for c in cols])
        out[kind] = len(rows)
    return symbol, out

if __name__ == "__main__":
    import datetime as dt
    uni = list(csv.DictReader(open(ROOT / "universe.csv")))
    jobs = [(r["symbol"], int(dt.datetime.fromisoformat(r["launch_time"].replace("Z", "+00:00")).timestamp())) for r in uni]
    with ThreadPoolExecutor(6) as ex:
        for i, (sym, n) in enumerate(ex.map(lambda j: pull(*j), jobs)):
            print(i, sym, n, flush=True)
