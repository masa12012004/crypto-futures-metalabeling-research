#!/usr/bin/env python3
"""Step 1 - assemble the point-in-time hourly panel (live + delisted perps).

Bars are indexed by their START time k (bar k covers [k, k+1h)).
Outputs data/panel_1h.npz with T x N float32 matrices.
"""
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
uni = pd.read_csv(ROOT / "universe.csv")
exp = pd.read_csv(ROOT / "data" / "expired_perps.csv")
uni["settle"] = pd.NaT
exp["settle"] = pd.to_datetime(exp.settlement_time, utc=True)
meta = pd.concat([uni[["symbol", "description", "contract_value", "launch_time", "settle"]],
                  exp[["symbol", "description", "contract_value", "launch_time", "settle"]]], ignore_index=True)
meta = meta.drop_duplicates("symbol").reset_index(drop=True)
non_crypto = meta.description.str.contains("Stock|Gold|Silver|ETF|Index", case=False) | \
             meta.symbol.str.contains(r"^(?:PAXG|XAUT|SLVON)", regex=True)
meta["crypto"] = ~non_crypto
print("non-crypto excluded:", meta.symbol[non_crypto].tolist())

t0 = 1717200000
t1 = max(pd.read_csv(ROOT / "data/ohlcv_1h/BTCUSD.csv").time) - 3600     # drop the still-forming bar
grid = np.arange(t0, t1 + 1, 3600)
T, N = len(grid), len(meta)
M = {k: np.full((T, N), np.nan, np.float32) for k in ("open", "high", "low", "close", "vol_usd", "funding")}
for j, r in meta.iterrows():
    d = pd.read_csv(ROOT / f"data/ohlcv_1h/{r.symbol}.csv").drop_duplicates("time").set_index("time").reindex(grid)
    f = pd.read_csv(ROOT / f"data/funding_1h/{r.symbol}.csv").drop_duplicates("time").set_index("time").reindex(grid)
    if pd.notna(r.settle):                                   # API forward-fills after delisting: cut there
        cut = grid >= int(r.settle.timestamp()) - 3600
        d[cut] = np.nan; f[cut] = np.nan
    traded = d.volume.fillna(0).values > 0
    for k in ("open", "high", "low", "close"):
        M[k][:, j] = d[k].values
    M["vol_usd"][:, j] = np.where(traded, d.volume.values * float(r.contract_value) * d.close.values, 0.0)
    M["vol_usd"][np.isnan(M["close"][:, j]), j] = np.nan
    M["funding"][:, j] = f.close.values / 100.0 / 8.0        # % per 8h  ->  fraction per hour
np.savez_compressed(ROOT / "data/panel_1h.npz", grid=grid, symbols=np.array(meta.symbol.tolist()),
                    crypto=meta.crypto.values, **M)
live = np.isfinite(M["close"]).sum(1)
print("T,N", T, N, "| crypto", int(meta.crypto.sum()), "| listed per time: first", live[0], "mid", live[T // 2], "last", live[-1])
print(pd.to_datetime(grid[[0, -1]], unit="s"))
