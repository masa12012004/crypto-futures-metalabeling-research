#!/usr/bin/env python3
"""Step 9 - hourly, trade-level backtest with LEVERAGE (isolated margin, liquidation, stops, funding, fees, spread).

Every proposed trade owns one slot of the account (1 / number of slots of equity as margin) and takes notional = slot x L.
    L = 0 .. 10.   All slots at 10x  <=>  account gross 10x.   L <= 1 keeps the unused margin idle.
Liquidation: adverse move >= 1/L - 1% maintenance  ->  the slot's whole margin is lost.
Shield (deterministic, not learned - Yang & Malik 2026): stop at min(3 sigma, 70% of the liquidation distance), 24h re-entry lock
after a stop, 24h time exit, half size when market volatility is in its top decile, drawdown ladder -5/-10/-15% (x0.5/x0.25/halt 72h).

Meter policy:
    per trade   l_i = lamK(bucket of p_i) / sigma24_i          Kelly leverage of that kind of trade, measured on closed trades
    account     m_t = min(c x Kelly, 0.5 x Foster-Hart) of the trailing 90-day daily returns of the l-book (a shadow book that always runs)
    hard caps   L_i = min(10, GEV 1%-liquidation ceiling of the coin (Jalan et al.), m_t x l_i)
"""
import sys, json, time, warnings
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import genextreme

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
H, STEP, Q = 24, 4, 8
FEE, SLIP, KS, MM, LMAX = 0.0005 * 1.18, 0.0010, 3.0, 0.01, 10.0
RETRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 24

A = np.load(ROOT / "data/arrays.npz"); Pn = np.load(ROOT / "data/panel_1h.npz")
grid, syms, PX, FUND = A["grid"], A["symbols"], A["PX"], A["funding"]
HI, LO = Pn["high"].astype(float), Pn["low"].astype(float)
T, N = PX.shape
snap = pd.read_csv(ROOT / "data/ticker_snapshot.csv").set_index("symbol").spread_bps
COST = FEE + np.array([max(snap.get(s, 20.0) / 2, 0.5) / 1e4 for s in syms])
D = pd.read_parquet(ROOT / f"data/trades_{RETRAIN}.parquet").sort_values(["k", "sl_id", "side", "j"]).reset_index(drop=True)
for c in ("lamK", "lamFH", "p"): D[c] = D[c].fillna(0.0)


# ---------------- GEV liquidation ceiling per coin and side, refit every 30 days on <= 365 daily block maxima
def gev_caps():
    f = ROOT / "data/gev_caps.npz"
    if f.exists(): z = np.load(f); return z["kk"], z["cap"]
    nb = T // 24; o = PX[:nb * 24].reshape(nb, 24, N)[:, 0]
    dn = 1 - np.nanmin(LO[:nb * 24].reshape(nb, 24, N), 1) / o; up = np.nanmax(HI[:nb * 24].reshape(nb, 24, N), 1) / o - 1
    used = np.unique(D.j.values); kk = np.arange(120, nb, 30); cap = np.full((len(kk), N, 2), 1.0)
    for a, b in enumerate(kk):
        for j in used:
            for s, M in enumerate((dn, up)):                 # s=0 long (down moves hurt), s=1 short
                v = M[max(0, b - 365):b, j]; v = v[np.isfinite(v) & (v > 0)]
                if len(v) < 60: continue
                try:
                    c, loc, sc = genextreme.fit(v); md = genextreme.ppf(0.99, c, loc, sc)
                    if not np.isfinite(md) or md <= 0: md = v.max()
                except Exception:
                    md = v.max()
                cap[a, j, s] = 1.0 / (min(md, 5 * v.max()) + MM)
    np.savez(f, kk=kk * 24, cap=cap); return kk * 24, cap


GK, GC = gev_caps()
gi = np.clip(np.searchsorted(GK, D.k.values, side="right") - 1, 0, len(GK) - 1)
D["L_gev"] = np.where(D.k.values >= GK[0], GC[gi, D.j.values.astype(int), (D.side.values < 0).astype(int)], 1.0)
ks_all = np.sort(D.k.unique())
mv = D.groupby("k").m_lsig.first().reindex(ks_all)
STRESS = (mv.rolling(540, min_periods=90).rank(pct=True) > 0.9).astype(float)      # top decile of market vol over the last 90 days
STRESS = dict(zip(ks_all, 1 - 0.5 * STRESS.values))


def simulate(Dp, L, nsl, shield=True, mult=None, netcap=3.0, frac=None):
    """Dp: proposed trades (sorted by k), L: leverage per trade, nsl: number of proposers sharing the account."""
    frac = frac or 1.0 / ((H // STEP) * 2 * Q * nsl)
    kv = Dp.k.values; jv = Dp.j.values.astype(int); sv = Dp.side.values.astype(float); sg = Dp.sig24.values
    starts = dict(zip(*np.unique(kv, return_index=True))); ends = dict(zip(np.unique(kv), np.r_[np.unique(kv, return_index=True)[1][1:], len(kv)]))
    K0, K1 = int(kv.min()), T - 1
    E = 1.0; peak = 1.0; halt = -1; lock = {}
    pj = np.zeros(0, int); pu = np.zeros(0); pe = np.zeros(0); px_trig = np.zeros(0); pliq = np.zeros(0, bool); pm = np.zeros(0); pexp = np.zeros(0, int)
    rec = np.zeros((K1 - K0, 7)); nliq = nstop = 0
    for k in range(K0, K1):
        E0 = E; cost = 0.0
        if k in starts:
            o = PX[k, pj]; ex = pexp <= k
            old = np.zeros(N); np.add.at(old, pj[ex], pu[ex] * np.where(np.isfinite(o[ex]), o[ex], pe[ex]))
            keep = ~ex; pj, pu, pe, px_trig, pliq, pm, pexp = pj[keep], pu[keep], pe[keep], px_trig[keep], pliq[keep], pm[keep], pexp[keep]
            sl = slice(starts[k], ends[k]); j, s, Lk = jv[sl], sv[sl], L[sl].copy()
            sc = 1.0
            if shield:
                dd = E / peak - 1
                if k < halt: sc = 0.0
                elif dd < -0.15: sc = 0.0; halt = k + 72; peak = E          # cool-off, then start a fresh high-water mark
                elif dd < -0.10: sc = 0.25
                elif dd < -0.05: sc = 0.5
                sc *= STRESS.get(k, 1.0)
                Lk = np.where([lock.get((a, b), -1) > k for a, b in zip(j, s)], 0.0, Lk)
            if mult is not None: Lk = Lk * mult.get(k, 0.0)
            Lk = np.minimum(Lk, LMAX) * sc
            Lk[Lk < 0.05] = 0.0
            e = PX[k, j]; Lk[~np.isfinite(e)] = 0.0
            nt = E * frac * Lk * s                                           # signed notional
            net0 = float((pu * np.nan_to_num(PX[k, pj])).sum()) / E
            for sign in (1, -1):                                             # net-exposure cap
                add = nt[nt * sign > 0].sum() * sign / E; room = netcap - sign * net0
                if add > max(room, 0) + 1e-12: nt[nt * sign > 0] *= max(room, 0) / add
            new = np.zeros(N); np.add.at(new, j, nt)
            cost = float((np.abs(new - old) * COST).sum())
            m = nt != 0
            if m.any():
                Lm = np.maximum(np.abs(nt[m]) / (E * frac), 1.0); dl = 1.0 / Lm - MM
                d = np.minimum(KS * sg[sl][m], 0.7 * dl) if shield else np.full(m.sum(), np.inf)
                trig = np.minimum(d, dl)
                pj = np.r_[pj, j[m]]; pu = np.r_[pu, nt[m] / e[m]]; pe = np.r_[pe, e[m]]
                px_trig = np.r_[px_trig, e[m] * (1 - s[m] * trig)]; pliq = np.r_[pliq, dl <= d]
                pm = np.r_[pm, np.abs(nt[m]) / Lm]; pexp = np.r_[pexp, np.full(m.sum(), k + H)]
        fund = 0.0; pnl = 0.0
        if len(pj):
            o = PX[k, pj]; o1 = PX[k + 1, pj]; hi = HI[k, pj]; lo = LO[k, pj]
            dead = ~np.isfinite(o)
            o = np.where(dead, pe, o); o1 = np.where(np.isfinite(o1), o1, o); hi = np.where(np.isfinite(hi), hi, o); lo = np.where(np.isfinite(lo), lo, o)
            lg = pu > 0
            hit = np.where(lg, np.minimum(lo, o) <= px_trig, np.maximum(hi, o) >= px_trig) & ~dead
            fill = np.where(lg, np.minimum(o, px_trig), np.maximum(o, px_trig))
            fund = float((pu * o * FUND[k, pj]).sum())
            bar = np.where(hit, pu * (fill - o), pu * (o1 - o))
            if hit.any():
                tot = pu * (fill - pe)                                       # P&L of the whole trade at the fill
                liq = hit & (pliq | (tot <= -pm))
                bar = np.where(liq, -pm - pu * (o - pe), bar)                # isolated margin: the slot's margin is gone, no more
                st = hit & ~liq
                cost += float((np.abs(pu[st]) * fill[st] * (COST[pj[st]] + SLIP)).sum())
                nliq += int(liq.sum()); nstop += int(st.sum())
                for a, b in zip(pj[hit], np.sign(pu[hit])): lock[(int(a), float(b))] = k + 24
            pnl = float(bar.sum())
            keep = ~(hit | dead); pj, pu, pe, px_trig, pliq, pm, pexp = pj[keep], pu[keep], pe[keep], px_trig[keep], pliq[keep], pm[keep], pexp[keep]
        E = E + pnl - fund - cost; peak = max(peak, E)
        if E <= 1e-6: rec[k - K0:, 0] = 0; rec[k - K0, 0] = -1; break
        ntl = pu * np.nan_to_num(PX[k + 1, pj])
        rec[k - K0] = (E / E0 - 1, pnl / E0, cost / E0, fund / E0, np.abs(ntl).sum() / E, ntl.sum() / E, len(pj))
    df = pd.DataFrame(rec, columns=["net", "px", "cost", "fund", "gross_exp", "net_exp", "npos"], index=pd.to_datetime(grid[K0:K1], unit="s"))
    df.attrs.update(nliq=nliq, nstop=nstop); return df


def account_mult(shadow, c, fh=0.5, win=90, shrink=0.5):
    """Account multiplier per decision time from the trailing daily returns of the shadow book: min(c x Kelly, fh x Foster-Hart)."""
    d = ((1 + shadow.net).resample("1D").prod() - 1)
    lam = np.r_[np.linspace(0.02, 2, 60), np.linspace(2.1, 60, 120)]
    out = {}
    v = d.values; idx = d.index
    for i in range(len(d)):
        w = v[max(0, i - win):i]                                             # days strictly before today
        m = 0.0
        if len(w) >= 30 and w.mean() > 0:
            w2 = w - (1 - shrink) * w.mean()                                 # shrink the mean: half the trailing edge is assumed luck
            ok = lam < 0.95 / max(-w2.min(), 1e-9)
            g = np.full(len(lam), -np.inf); g[ok] = np.log1p(np.outer(lam[ok], w2)).mean(1)
            ik = int(g.argmax())
            if g[ik] > 0:
                neg = np.nonzero(g[ik:] <= 0)[0]; lfh = lam[ik + neg[0]] if len(neg) else lam[ok][-1]
                m = min(c * lam[ik], fh * lfh)
        out[idx[i]] = m
    s = pd.Series(out)
    kt = pd.to_datetime(grid[ks_all], unit="s")
    return dict(zip(ks_all, s.reindex(kt.floor("1D")).fillna(0.0).values))


daily = lambda x: (1 + x).resample("1D").prod() - 1


def met(df, a=None, b=None):
    h = df if a is None else df[(df.index >= a) & (df.index < b)]
    if len(h) < 48: return None
    d = daily(h.net); eq = (1 + h.net).cumprod(); dd = (eq / eq.cummax() - 1).min(); yrs = len(h) / 8760
    return dict(ret=float(eq.iloc[-1] - 1), ann=float(max(eq.iloc[-1], 1e-9) ** (1 / yrs) - 1), vol=float(d.std() * np.sqrt(365)),
                sharpe=float(d.mean() / d.std() * np.sqrt(365)) if d.std() > 0 else 0.0, mdd=float(dd), gross=float(h.gross_exp.mean()),
                gross_max=float(h.gross_exp.max()), net_exp=float(h.net_exp.mean()), worst_day=float(d.min()))


segk = D.groupby("seg").k.agg(["min", "max"])
BND = {s: (pd.to_datetime(grid[segk.loc[s, "min"]], unit="s"), pd.to_datetime(grid[segk.loc[s, "max"]], unit="s") + pd.Timedelta(hours=4))
       for s in ("train", "test", "validation")}
BND["train"] = (BND["train"][0] + pd.Timedelta(days=45 + 30 + 90 + 5), BND["train"][1])     # after meter + calibration + account warm-up: same window for every book


def book(sleeves):
    Dp = D[D.sleeve.isin(sleeves)].reset_index(drop=True); return Dp, len(sleeves)


def run_meter(sleeves, c, fh=0.5, shield=True, perm=None, shadow=None):
    Dp, n = book(sleeves)
    l = (Dp.lamK / Dp.sig24).values
    if perm is not None:                                                     # null: same leverages, handed to random trades of the same time
        rng = np.random.default_rng(perm); l = pd.Series(l).groupby(Dp.k.values).transform(lambda v: rng.permutation(v.values)).values
    l = np.minimum(l, Dp.L_gev.values)
    if shadow is None: shadow = simulate(Dp, np.minimum(l, LMAX), n, shield=False)
    mult = account_mult(shadow, c, fh)
    df = simulate(Dp, l, n, shield=shield, mult=mult)
    return df, shadow, mult


if __name__ == "__main__":
    t0 = time.time(); R = {}; res = {}
    fmt = lambda m: "n/a" if m is None else f"{m['ret']:+8.1%} Sh {m['sharpe']:+5.2f} DD {m['mdd']:6.1%} lev {m['gross']:4.2f}"

    def show(name, df):
        R[name] = df; res[name] = {s: met(df, *BND[s]) for s in BND} | {"liquidations": df.attrs.get("nliq"), "stops": df.attrs.get("nstop")}
        print(f"{name:34s} | " + " | ".join(f"{s[:5]} {fmt(res[name][s])}" for s in BND) + f" | liq {df.attrs.get('nliq')} stop {df.attrs.get('nstop')} ({time.time() - t0:.0f}s)", flush=True)

    # ---- 1. fixed leverage, no meter: what leverage alone does
    for sl in ("mom", "mom2", "rnn"):
        Dp, n = book([sl])
        for Lc in (1.0, 3.0, 10.0):
            show(f"{sl} fixed {Lc:.0f}x no shield", simulate(Dp, np.full(len(Dp), Lc), n, shield=False))
        show(f"{sl} fixed 1x shield", simulate(Dp, np.full(len(Dp), 1.0), n, shield=True))
        show(f"{sl} fixed 3x shield", simulate(Dp, np.full(len(Dp), 3.0), n, shield=True))
    # ---- 2. meter: choose c on TRAIN only
    best = {}
    for name, sls in (("mom", ["mom"]), ("mom2", ["mom2"]), ("rnn", ["rnn"]), ("all", ["mom", "mom2", "rnn"])):
        sh = None; cand = {}
        for c in (0.25, 0.5, 1.0):
            df, sh, mult = run_meter(sls, c, shadow=sh); cand[c] = (df, mult)
            m = met(df, *BND["train"]); print(f"   {name} c={c}: train {fmt(m)}", flush=True)
        if name == "all": R["shadow all"] = sh
        show(f"{name} meter shadow (l-book, m=1)", sh)
        cb = max(cand, key=lambda c: np.log1p(daily(cand[c][0].net[(cand[c][0].index >= BND['train'][0]) & (cand[c][0].index < BND['train'][1])])).sum())
        best[name] = cb; show(f"{name} METER (c={cb} picked on train)", cand[cb][0])
        if name == "all":
            pd.Series(cand[cb][1]).to_csv(ROOT / "data/account_mult.csv")
            show("all METER no shield", run_meter(sls, cb, shield=False, shadow=sh)[0])
    # ---- 3. null: the same leverages handed to random trades
    nul = []
    for seed in range(8):
        df, _, _ = run_meter(["mom", "mom2", "rnn"], best["all"], perm=seed)
        nul.append({s: met(df, *BND[s]) for s in BND}); print(f"   null {seed}: " + " | ".join(fmt(nul[-1][s]) for s in BND), flush=True)
    res["null_all"] = nul
    res["bounds"] = {s: [str(a), str(b)] for s, (a, b) in BND.items()}; res["best_c"] = best
    json.dump(res, open(OUT / f"leverage_results_{RETRAIN}.json", "w"), indent=1)
    pd.DataFrame({n: r.net for n, r in R.items()}).to_parquet(ROOT / f"data/lev_bt_{RETRAIN}.parquet")
    pd.DataFrame({n: r.gross_exp for n, r in R.items()}).to_parquet(ROOT / f"data/lev_gross_{RETRAIN}.parquet")
