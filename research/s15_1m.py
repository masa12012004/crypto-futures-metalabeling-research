#!/usr/bin/env python3
"""Step 15 - 1-MINUTE test on the last 90 days (Delta 1m bars).

Features from closed 1m bars; a decision every 5 minutes; enter at the open of the next minute; hold 60 minutes; stop at 2 x 60-min sigma.
Two shallow GBMs per refit (P(long ends net-positive), P(short ends net-positive)), re-fitted DAILY on the trailing 30 days of
trades whose outcome is already known.  First 30 days = warm-up, so every scored trade is out of sample.
Costs: CoinDCX taker 0.05% + 18% GST per side, half the quoted spread per side, 0.10% extra slippage on stops.
Account: Rs 10,000, at most 5 positions, one per coin, 1/5 of equity each (fractional size - lot limits ignored here)."""
import json, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "outputs"
HZ, DEC, KS, FEE, SLIP, NPOS = 60, 5, 2.0, 0.0005 * 1.18, 0.0010, 5
uni = pd.read_csv(ROOT / "universe.csv").set_index("symbol"); snap = pd.read_csv(ROOT / "data/ticker_snapshot.csv").set_index("symbol").spread_bps
files = {p.stem: p for p in (ROOT / "data/ohlcv_1m").glob("*.csv")}
dv = {}
for s, p in files.items():
    if s not in uni.index or any(x in uni.description[s] for x in ("Stock", "Gold", "Silver", "ETF", "Index")): continue
    d = pd.read_csv(p, usecols=["close", "volume"]); dv[s] = float((d.close * d.volume).sum() * uni.contract_value[s]) if len(d) > 100_000 else 0.0
top = sorted(dv, key=dv.get, reverse=True)[:20]; SY = list(dict.fromkeys(["BTCUSD", "ETHUSD", "LTCUSD"] + top)); print("universe", SY)
t0 = max(pd.read_csv(files[s], usecols=["time"]).time.iloc[0] for s in SY); t1 = pd.read_csv(files["BTCUSD"], usecols=["time"]).time.iloc[-1]
grid = np.arange(t0, t1 + 1, 60); T = len(grid); N = len(SY)
O, Hh, L, C, V = (np.full((T, N), np.nan) for _ in range(5))
for j, s in enumerate(SY):
    d = pd.read_csv(files[s]).drop_duplicates("time").set_index("time").reindex(grid)
    cf = d.close.ffill()
    C[:, j] = cf.values; O[:, j] = d.open.fillna(cf).values; Hh[:, j] = d.high.fillna(cf).values; L[:, j] = d.low.fillna(cf).values; V[:, j] = d.volume.fillna(0).values
COST = FEE + np.array([max(snap.get(s, 20.0) / 2, 0.5) / 1e4 for s in SY]); print("round-trip cost bps", dict(zip(SY[:6], np.round(2e4 * COST[:6], 1))))
lc = pd.DataFrame(np.log(C)); r1 = lc.diff()
F = {}
for w in (1, 5, 15, 60, 240): F[f"r{w}"] = lc.diff(w)
for w in (15, 60, 240): F[f"v{w}"] = r1.rolling(w).std()
sig60 = (r1.rolling(240).std() * np.sqrt(HZ)).values
F["vr"] = F["v15"] / F["v240"]; F["z60"] = F["r60"] / (F["v240"] * np.sqrt(60)); F["z5"] = F["r5"] / (F["v60"] * np.sqrt(5))
vv = pd.DataFrame(V); F["vs"] = np.log1p(vv.rolling(5).sum()) - np.log1p(vv.rolling(240).sum() / 48)
hi60 = pd.DataFrame(Hh).rolling(60).max(); lo60 = pd.DataFrame(L).rolling(60).min(); F["pos60"] = (pd.DataFrame(C) - lo60) / (hi60 - lo60 + 1e-12) - 0.5
F["clv"] = ((pd.DataFrame(C) - pd.DataFrame(L)) / (pd.DataFrame(Hh) - pd.DataFrame(L) + 1e-12) - 0.5).rolling(5).mean()
for w in (1, 5, 15):
    F[f"btc{w}"] = pd.DataFrame(np.repeat(F[f"r{w}"][[0]].values, N, 1)); F[f"lag{w}"] = F[f"btc{w}"] - F[f"r{w}"]      # BTC move minus own move
F["mk15"] = pd.DataFrame(np.repeat(F["r15"].mean(1).values[:, None], N, 1))
hod = (grid % 86400) / 86400
F["hs"] = pd.DataFrame(np.repeat(np.sin(2 * np.pi * hod)[:, None], N, 1)); F["hc"] = pd.DataFrame(np.repeat(np.cos(2 * np.pi * hod)[:, None], N, 1))
F["cost_sig"] = pd.DataFrame(np.repeat(COST[None, :], T, 0) / sig60)
names = list(F); dec = np.arange(300, T - HZ - 2, DEC)
tt, jj = np.meshgrid(dec, np.arange(N), indexing="ij"); tt, jj = tt.ravel(), jj.ravel()
X = np.column_stack([F[n].values[tt, jj] for n in names]).astype(np.float32); sg = sig60[tt, jj]
ok = np.isfinite(X).all(1) & np.isfinite(sg) & (sg > 0); tt, jj, X, sg = tt[ok], jj[ok], X[ok], sg[ok]
hh = np.arange(HZ + 1); res = {}
for side in (1, -1):
    r = np.zeros(len(tt)); stp = np.zeros(len(tt), bool)
    for a in range(0, len(tt), 200_000):
        b = slice(a, a + 200_000); kk = tt[b][:, None] + 1 + hh[None, :]; j = jj[b][:, None]
        o = O[kk, j]; e = o[:, 0]; ao = side * (o / e[:, None] - 1)
        ext = L[kk[:, :HZ], j] if side > 0 else Hh[kk[:, :HZ], j]; ae = np.minimum(side * (ext / e[:, None] - 1), ao[:, :HZ])
        d = KS * sg[b]; hit = ae <= -d[:, None]; st = hit.any(1); h = hit.argmax(1); rr = ao[:, HZ].copy()
        i = np.nonzero(st)[0]; rr[i] = np.minimum(ao[i, h[i]], -d[i]) - SLIP; r[b] = rr; stp[b] = st
    res[side] = (r, r - 2 * COST[jj], stp)
day = tt // 1440; nd = int(day.max()) + 1; P = {1: np.full(len(tt), np.nan), -1: np.full(len(tt), np.nan)}; imp = np.zeros(len(names)); t_ = time.time()
for d in range(30, nd):
    te = day == d; tr = (tt + 1 + HZ < d * 1440) & (day >= d - 30)
    for side in (1, -1):
        m = lgb.LGBMClassifier(n_estimators=80, max_depth=3, num_leaves=8, learning_rate=0.05, subsample=0.5, subsample_freq=1, colsample_bytree=0.7,
                               min_child_samples=300, reg_lambda=5.0, random_state=0, verbose=-1, n_jobs=3).fit(X[tr], res[side][1][tr] > 0)
        P[side][te] = m.predict_proba(X[te])[:, 1]; imp += m.booster_.feature_importance("gain")
    if d % 15 == 0: print(f"  day {d}/{nd} train rows {tr.sum()} {time.time() - t_:.0f}s", flush=True)
D = pd.concat([pd.DataFrame({"t": tt, "j": jj, "side": s, "p": P[s], "gross": res[s][0], "net": res[s][1], "stop": res[s][2], "day": day}) for s in (1, -1)], ignore_index=True)
D = D[D.p.notna()].reset_index(drop=True); D["seg"] = np.where(D.day < 54, "train", np.where(D.day < 81, "test", "validation")); D["sym"] = np.array(SY)[D.j.values]
print("\nfeature importance:", pd.Series(imp, index=names).sort_values(ascending=False).head(8).round(0).to_dict())
print("\nAll scored candidates: share ending net-positive", round((D.net > 0).mean(), 3), "| mean gross bps", round(D.gross.mean() * 1e4, 2), "| mean net bps", round(D.net.mean() * 1e4, 2),
      "| median 60-min sigma bps", round(np.median(sg) * 1e4, 1))
q = pd.cut(D.p, [0, .2, .3, .35, .4, .45, .5, .55, .6, 1])
tab = D.groupby(q, observed=True).agg(n=("net", "size"), p_said=("p", "mean"), won=("net", lambda v: (v > 0).mean()), gross_bps=("gross", lambda v: v.mean() * 1e4), net_bps=("net", lambda v: v.mean() * 1e4))
print(tab.round(3).to_string()); tab.to_csv(OUT / "m1_meter_table.csv")
D.to_parquet(ROOT / "data/m1_candidates.parquet")


def account(Dc, bar, seed=None):
    E = 10_000.0; rng = np.random.default_rng(seed) if seed is not None else None; busy = {}; rows = []; curve = []
    for t, g in Dc.groupby("t", sort=True):
        for j in [j for j, (te, _) in busy.items() if te <= t]: E += busy.pop(j)[1]
        if len(busy) < NPOS:
            g = g.sample(frac=1, random_state=int(rng.integers(1 << 30))) if rng is not None else g[g.p >= bar].sort_values("p", ascending=False)
            for r in g.itertuples():
                if len(busy) >= NPOS: break
                if r.j in busy: continue
                busy[r.j] = (t + 1 + HZ, E / NPOS * r.net); rows.append((t, r.sym, r.side, r.p, r.net, r.seg, r.stop))
        curve.append((t, E))
    for j in list(busy): E += busy.pop(j)[1]
    curve.append((curve[-1][0] + HZ, E))
    return pd.Series(dict(curve)), pd.DataFrame(rows, columns=["t", "sym", "side", "p", "net", "seg", "stop"])


def rep(name, Dc, bar, seed=None):
    eq, tr = account(Dc, bar, seed); out = {}
    for s in ("train", "test", "validation"):
        m = Dc[Dc.seg == s]; e = eq[(eq.index >= m.t.min()) & (eq.index <= m.t.max() + HZ + 1)]; x = tr[tr.seg == s]
        out[s] = dict(ret=float(e.iloc[-1] / e.iloc[0] - 1), mdd=float((e / e.cummax() - 1).min()), n=len(x), win=float((x.net > 0).mean()) if len(x) else 0, net_bps=float(x.net.mean() * 1e4) if len(x) else 0)
    out["end"] = float(eq.iloc[-1]); out["mdd"] = float((eq / eq.cummax() - 1).min()); out["trades"] = len(tr); out["long_share"] = float((tr.side > 0).mean()) if len(tr) else 0
    print(f"{name:32s} Rs10000->{out['end']:7.0f} DD{out['mdd']:6.1%} trades {out['trades']:5d} | " + " | ".join(f"{s[:5]} {out[s]['ret']:+6.1%} n={out[s]['n']} win {out[s]['win']:.0%} {out[s]['net_bps']:+.1f}bps" for s in ("train", "test", "validation")), flush=True)
    return eq, out


R = {}; EQ = {}
print("\nAccount backtests (days 30-90, all out of sample; train = days 30-54, test = 54-81, validation = 81-90)")
for nm, Dc in (("top-20 + majors", D), ("BTC/ETH/LTC only", D[D.sym.isin(["BTCUSD", "ETHUSD", "LTCUSD"])])):
    for bar in (0.45, 0.50, 0.55):
        EQ[f"{nm} p>={bar}"], R[f"{nm} p>={bar}"] = rep(f"{nm} p>={bar}", Dc, bar)
    EQ[f"{nm} random"], R[f"{nm} random"] = rep(f"{nm} random picks", Dc, 0, seed=1)
json.dump(R, open(OUT / "m1_results.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, MUTE, GRIDC, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRIDC, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
fig, ax = plt.subplots(figsize=(11, 5.2))
for lab, k, c, lw in (("Top-20 + majors, random picks", "top-20 + majors random", "#8a8983", 1.3), ("BTC/ETH/LTC, reading >= 0.50", "BTC/ETH/LTC only p>=0.5", "#eb6834", 1.8), ("Top-20 + majors, reading >= 0.50", "top-20 + majors p>=0.5", "#2a78d6", 2.4)):
    e = EQ[k]; x = pd.to_datetime(grid[e.index.values.astype(int).clip(max=T - 1)], unit="s"); ax.plot(x, e.values, color=c, lw=lw, label=lab)
    ax.annotate(f"Rs {e.iloc[-1]:,.0f}", (x[-1], e.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.axhline(10_000, color=GRIDC, lw=1, zorder=0); ax.grid(axis="y", color=GRIDC, lw=0.6); ax.set_ylabel("Account value, Rs (after fees and spread)"); ax.legend(frameon=False, loc="lower left", fontsize=9)
ax.set_title("1-minute data, 60-minute trades, decision every 5 minutes - last 60 days, all out of sample", loc="left", fontsize=11.5, color=INK)
fig.tight_layout(); fig.savefig(OUT / "m1_equity.png", dpi=150)
