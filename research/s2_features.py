#!/usr/bin/env python3
"""Step 2 - causal feature library, labels, point-in-time universe, TCN sequence channels.

Convention: every quantity is first computed "as of the close of bar j" and then shifted by one bar,
so row k (the decision instant = start of bar k) only ever sees bars <= k-1.  The label for row k is
the return from open[k] to open[k+H]: the fill price is strictly after the information set.
"""
import warnings, gc
import numpy as np, pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
H = 24                       # label horizon (hours)
TRAIN_RANK, MKT_RANK = 80, 30
Z = np.load(ROOT / "data/panel_1h.npz", allow_pickle=False)
grid, syms, crypto = Z["grid"], Z["symbols"], Z["crypto"]
T, N = len(grid), len(syms)
df = lambda a: pd.DataFrame(np.asarray(a, dtype=np.float64))
O, Hi, Lo, C, V, F = (df(Z[k]) for k in ("open", "high", "low", "close", "vol_usd", "funding"))
listed = C.notna()
traded = (V.fillna(0) > 0)
lc = np.log(C)
r1 = lc.diff().where(listed).clip(-0.5, 0.5)     # hourly log return, close-to-close


def rs(x, w, mp=None):
    return x.rolling(w, min_periods=mp or max(2, w // 2))


# ---------------- point-in-time universe ----------------
age = listed.cumsum()
V0 = V.fillna(0)
dv168 = rs(V0, 168, 120).mean().where(listed)
trfrac = rs(traded.astype(float), 168, 120).mean()
base_ok = listed & (age >= 720) & (trfrac >= 0.90) & pd.DataFrame(np.tile(crypto, (T, 1)))
liq_rank = dv168.where(base_ok).rank(axis=1, ascending=False)
elig_tr = (liq_rank <= TRAIN_RANK)
mkt_set = (liq_rank <= MKT_RANK).shift(1).fillna(False)
mkt = r1.where(mkt_set).mean(axis=1).fillna(0.0)          # equal-weight liquid-market factor
btc = r1[int(np.where(syms == "BTCUSD")[0][0])].fillna(0.0)

# ---------------- risk: vol, beta, residuals (factor model: Kakushadze / Brigida) ----------------
sig = r1.ewm(halflife=72, min_periods=72).std()            # hourly total vol
ew = dict(halflife=240, min_periods=240)
mvar = mkt.ewm(**ew).var()
cov = r1.mul(mkt, axis=0).ewm(**ew).mean() - r1.ewm(**ew).mean().mul(mkt.ewm(**ew).mean(), axis=0)
beta = cov.div(mvar, axis=0).clip(-1, 4)
e = r1 - beta.shift(1).mul(mkt, axis=0)                    # idiosyncratic return, using the prior beta
isig = e.ewm(halflife=72, min_periods=72).std()
r2m = (1 - (isig ** 2) / (sig ** 2)).clip(0, 1)

# ---- streaming sink: shift to the decision instant, cross-sectional rank, keep eligible rows only (RAM-lean) ----
sh = lambda x: x.shift(1)
elig_k = sh(elig_tr).fillna(False).values.astype(bool)
rank_k = sh(liq_rank).values
PX = O.where(O.notna(), C.shift(1)).where(listed).values            # price at instant k
rows_k, rows_j = np.where(elig_k & np.isfinite(PX))
out = pd.DataFrame({"k": rows_k.astype(np.int32), "j": rows_j.astype(np.int16)})
RAW = ("mom24", "res24", "ou_s168", "fund168", "lsig")
names = []


class Sink(dict):
    def __setitem__(self, n, frame):
        a = sh(frame).values
        rk = pd.DataFrame(np.where(elig_k, a, np.nan)).rank(axis=1, pct=True).values - 0.5
        out[n] = np.nan_to_num(rk[rows_k, rows_j], nan=0.0).astype(np.float32)
        if n in RAW:
            out[n + "_raw"] = a[rows_k, rows_j].astype(np.float32)
        names.append(n)
        gc.collect()


feats = Sink()
for h in (1, 4, 24, 72, 168, 720):
    feats["mom%d" % h] = rs(r1, h, max(1, h // 2)).sum() / (sig * np.sqrt(h))
    if h <= 168:
        feats["res%d" % h] = rs(e, h, max(1, h // 2)).sum() / (isig * np.sqrt(h))
feats["beta"], feats["r2m"], feats["lsig"], feats["lisig"] = beta, r2m, np.log(sig), np.log(isig)

# ---------------- Ornstein-Uhlenbeck s-score of the cumulative residual: dX = kappa (m - X) dt + s dW ----------------
X = e.fillna(0).cumsum().where(listed)
for W in (72, 168):
    Xl = X.shift(1)
    mx, ml = rs(X, W).mean(), rs(Xl, W).mean()
    cxl = rs(X * Xl, W).mean() - mx * ml
    vl = rs(Xl * Xl, W).mean() - ml * ml
    vx = rs(X * X, W).mean() - mx * mx
    b = (cxl / vl).clip(0.02, 0.995)                       # AR(1) coefficient = exp(-kappa * dt)
    m = (mx - b * ml) / (1 - b)
    seq = np.sqrt(((vx - b * b * vl).clip(lower=1e-12)) / (1 - b * b))
    feats["ou_s%d" % W] = ((X - m) / seq).clip(-6, 6)
    feats["ou_k%d" % W] = -np.log(b)

# ---------------- Hurst exponent by variance scaling: Var(r_q) = q^(2H) Var(r_1) ----------------
for q in (4, 12):
    rq = rs(r1, q, q).sum()
    feats["hurst%d" % q] = (np.log(rs(rq, 336, 200).var() / rs(r1, 336, 200).var()) / (2 * np.log(q))).clip(0, 1)

# ---------------- range-based volatility (Parkinson) and its term structure ----------------
hl2 = (np.log(Hi / Lo) ** 2).where(listed)
pk24 = np.sqrt(rs(hl2, 24).mean() / (4 * np.log(2)))
pk168 = np.sqrt(rs(hl2, 168).mean() / (4 * np.log(2)))
feats["lpk168"] = np.log(pk168.clip(lower=1e-6))
feats["pk_ts"] = np.log((pk24 / pk168).clip(1e-3, 1e3))
lrng = np.log(np.sqrt(hl2).clip(lower=1e-6))
feats["volvol"] = rs(lrng, 168).std()
z = r1.div(sig.shift(1))
feats["skew168"], feats["kurt168"] = rs(z, 168).skew().clip(-5, 5), rs(z, 168).kurt().clip(-3, 30)
feats["max168"], feats["min168"] = rs(z, 168).max().clip(0, 15), rs(z, 168).min().clip(-15, 0)
dn = rs((r1.clip(upper=0)) ** 2, 168).mean()
up = rs((r1.clip(lower=0)) ** 2, 168).mean()
feats["semiasym"] = (up - dn) / (up + dn + 1e-12)

# ---------------- liquidity / order-flow proxies from OHLCV ----------------
feats["ldv"] = np.log(dv168.clip(lower=1.0))
feats["dvsurp"] = np.log((rs(V0, 24).mean() + 1) / (dv168 + 1))
feats["amihud"] = np.log((rs(r1.abs() / (V0 + 1e3), 168).mean()).clip(lower=1e-15))
feats["trfrac"] = trfrac
rng = (Hi - Lo)
clv = ((2 * C - Hi - Lo) / rng.where(rng > 0)).fillna(0).where(listed)   # close-location value in [-1, 1]
sv = clv * V0
for w in (4, 24, 168):
    feats["imb%d" % w] = rs(sv, w, max(2, w // 2)).sum() / (rs(V0, w, max(2, w // 2)).sum() + 1.0)

# ---------------- trend / mean-reversion state ----------------
for w in (24, 168):
    feats["dma%d" % w] = (lc - rs(lc, w).mean()) / (sig * np.sqrt(w))
mx_, mn_ = rs(C, 168).max(), rs(C, 168).min()
feats["donch"] = ((C - mn_) / (mx_ - mn_).where((mx_ - mn_) > 0)).fillna(0.5)
feats["rsi24"] = rs(r1.clip(lower=0), 24).mean() / (rs(r1.abs(), 24).mean() + 1e-12)
feats["corr_m"] = rs(r1, 168).corr(mkt)

# ---------------- funding (perp carry / crowding) ----------------
f168 = rs(F, 168, 24).mean()
feats["fund"], feats["fund24"], feats["fund168"] = F, rs(F, 24, 8).mean(), f168
feats["fund_d"] = rs(F, 24, 8).mean() - f168

# ---------------- network momentum: catch-up to the most-correlated peers (Guo-Haerdle-Tao) ----------------
r4, r24 = rs(r1, 4, 2).sum(), rs(r1, 24, 12).sum()
p4, p24 = np.full((T, N), np.nan), np.full((T, N), np.nan)
R, R4, R24 = r1.values, r4.values, r24.values
for k0 in range(720, T, 24):
    win = R[k0 - 720:k0]
    ok = np.where(np.isfinite(win).mean(0) > 0.9)[0]
    if len(ok) < 12:
        continue
    cm = np.corrcoef(np.nan_to_num(win[:, ok]), rowvar=False)
    cm = np.nan_to_num(cm, nan=-1.0)
    np.fill_diagonal(cm, -1)
    top = np.argsort(-cm, axis=1)[:, :8]                    # 8 nearest neighbours by return correlation
    k1 = min(k0 + 24, T)
    a4, a24 = np.nan_to_num(R4[k0:k1][:, ok]), np.nan_to_num(R24[k0:k1][:, ok])
    p4[k0:k1, ok] = a4[:, top].mean(2) - a4
    p24[k0:k1, ok] = a24[:, top].mean(2) - a24
feats["peer4"], feats["peer24"] = df(p4) / (sig * 2), df(p24) / (sig * np.sqrt(24))

# ---------------- market-level (common) state variables ----------------
ms = mkt.ewm(halflife=72, min_periods=72).std()
hod = (grid // 3600) % 24
mfe = pd.DataFrame({
    "m_r4": rs(mkt, 4, 2).sum() / (ms * 2), "m_r24": rs(mkt, 24, 12).sum() / (ms * np.sqrt(24)),
    "m_r168": rs(mkt, 168, 84).sum() / (ms * np.sqrt(168)),
    "m_lsig": np.log(ms), "m_vts": np.log(mkt.ewm(halflife=12, min_periods=12).std() / ms),
    "m_disp": np.log(r24.where(elig_tr).std(axis=1)), "m_breadth": (r24.where(elig_tr) > 0).mean(axis=1),
    "m_fund": F.where(elig_tr).mean(axis=1) * 1e4, "m_btc24": rs(btc, 24, 12).sum(),
    "m_btc_rel": rs(btc - mkt, 168, 84).sum(),
    "hod_s": np.sin(2 * np.pi * hod / 24), "hod_c": np.cos(2 * np.pi * hod / 24),
    "dow": ((grid // 86400) + 4) % 7,
})
hmm_obs = pd.DataFrame({"r": mkt, "lv": np.log(rs(mkt ** 2, 24, 12).mean().clip(lower=1e-10)) / 2})

mfe_k, hmm_k = sh(mfe), sh(hmm_obs)
beta_k, sig_k, isig_k = sh(beta).values, sh(sig).values, sh(isig).values

# ---------------- execution prices and labels ----------------
lpx = np.log(PX)
fwd = np.full((T, N), np.nan)
fwd[:-H] = lpx[H:] - lpx[:-H]
mk_k = sh(liq_rank <= MKT_RANK).fillna(False).values.astype(bool)
mfwd = np.nanmean(np.where(mk_k, fwd, np.nan), axis=1)
yres = fwd - np.nan_to_num(beta_k) * mfwd[:, None]
ym = np.where(elig_k, yres, np.nan)
mu, sd = np.nanmean(ym, 1, keepdims=True), np.nanstd(ym, 1, keepdims=True)
y_z = np.clip((ym - mu) / sd, -5, 5)
y_rank = pd.DataFrame(ym).rank(axis=1, pct=True).values - 0.5

for c in mfe_k.columns:
    out[c] = mfe_k[c].values[rows_k].astype(np.float32)
out["liq_rank"] = rank_k[rows_k, rows_j].astype(np.float32)
out["y_z"], out["y_rank"] = y_z[rows_k, rows_j].astype(np.float32), y_rank[rows_k, rows_j].astype(np.float32)
out["y_res"], out["y_raw"] = yres[rows_k, rows_j].astype(np.float32), fwd[rows_k, rows_j].astype(np.float32)
out.to_parquet(ROOT / "data/features.parquet")

# ---------------- TCN sequence channels (as of bar close j; s3 reads windows ending at k-1) ----------------
ch = np.stack([
    (r1 / sig.shift(1)).clip(-8, 8).values, (e / isig.shift(1)).clip(-8, 8).values,
    np.tile((mkt / ms.shift(1)).clip(-8, 8).values[:, None], (1, N)),
    (lrng - np.log(pk168.shift(1).clip(lower=1e-6))).clip(-4, 4).values,
    np.log((V0 + 1) / (dv168.shift(1) + 1)).clip(-6, 6).values, clv.values,
    ((F - f168.shift(1)) * 1e4).clip(-5, 5).values,
    (r1.where(elig_tr).rank(axis=1, pct=True) - 0.5).values,
], axis=2)
ch = np.nan_to_num(ch, nan=0.0).astype(np.float32)

simple_oo = np.full((T, N), np.nan)
simple_oo[:-1] = PX[1:] / PX[:-1] - 1                                 # open-to-open simple return of bar k
np.savez_compressed(ROOT / "data/arrays.npz", grid=grid, symbols=syms, PX=PX, ret_oo=simple_oo,
                    funding=np.nan_to_num(F.values), beta=beta_k, sig=sig_k, isig=isig_k, elig=elig_k, rank=rank_k,
                    r1=r1.values, mkt=mkt.values, btc=btc.values, hmm=hmm_k.values, chan=ch,
                    feat_names=np.array(names))
cnt = elig_k.sum(1)
print("rows", len(out), "cols", out.shape[1], "| first instant with >=20 names:",
      pd.to_datetime(grid[np.argmax(cnt >= 20)], unit="s"))
print("names per instant (5/50/95 pct):", np.percentile(cnt[cnt > 0], [5, 50, 95]))
