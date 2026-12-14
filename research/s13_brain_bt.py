#!/usr/bin/env python3
"""Step 13 - Rs 10,000 account, at most 5 positions, a BRAIN that learns from every closed trade.

One pass through time: train -> test -> validation.  Nothing is reset between segments: what was learned is carried forward.

Every 4 hours
  1. the slow model (re-fitted daily, step 12) has scored all 80 candidates (40 coins x long/short)
  2. the brain re-scores them with what it has learned from its OWN trades:
       fast memory   online logistic layer over [slow score, the three RNN heads, momentum, lessons]; one SGD step per closed
                     trade (own trades count 3x, own losing trades 4.5x), and one small step per candidate it merely watched
       lessons       decayed "how did this go last time" tables: per coin+side, per side, per market regime+side
       caution       entry bar rises after every loss and falls slowly after wins; 3 losses in a row -> no new entries for 12h;
                     a coin that just lost is off-limits for 24h
  3. free slots are filled with the highest-probability candidates above the bar (max 5 open, one per coin, max 3 per side)
Risk: stop at 2 x 24h-sigma; size so a stop costs 1.5% of equity (halved below -5% drawdown, quartered below -10%), never more than
1/5 of equity per position (account <= 1x).  Real Delta lot sizes: a trade that cannot buy one whole lot is skipped.
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "outputs"
INR, CAP_INR, H, KS, RISK = 85.0, 10_000.0, 24, 2.0, 0.015
SRC, COINS, TAG = os.environ.get("SRC", "all"), os.environ.get("COINS", ""), os.environ.get("TAG", "brain")
NPOS, SIDEMAX, LEV, ROUNDUP = int(os.environ.get("NPOS", 5)), int(os.environ.get("SIDEMAX", 3)), float(os.environ.get("LEV", 1.0)), float(os.environ.get("ROUNDUP", 0.0))
FEE, SLIP = 0.0005 * 1.18, 0.0010
A = np.load(ROOT / "data/arrays.npz"); Pn = np.load(ROOT / "data/panel_1h.npz")
grid, syms, PX, FUND = A["grid"], A["symbols"], A["PX"], A["funding"]
HI, LO = Pn["high"].astype(float), Pn["low"].astype(float); T, N = PX.shape
snap = pd.read_csv(ROOT / "data/ticker_snapshot.csv").set_index("symbol").spread_bps
COST = FEE + np.array([max(snap.get(s, 20.0) / 2, 0.5) / 1e4 for s in syms])
cvm = pd.concat([pd.read_csv(ROOT / "universe.csv")[["symbol", "contract_value"]], pd.read_csv(ROOT / "data/expired_perps.csv")[["symbol", "contract_value"]]]).drop_duplicates("symbol").set_index("symbol").contract_value
CV = np.array([float(cvm.get(s, np.nan)) for s in syms])
if SRC == "mom":                                   # candidates = 7-day momentum picks, scored by the step-8 meter
    D = pd.read_parquet(ROOT / "data/trades_24.parquet"); D = D[D.sleeve == "mom"].copy(); D["p_gbm"] = D.p
else:
    D = pd.read_parquet(ROOT / "data/cand_brain.parquet")
TRADE_OK = np.ones(len(syms), bool)
if COINS: TRADE_OK = np.isin(syms, COINS.split(","))    # learn from every coin, trade only these
D = D[D.p_gbm.notna()].sort_values(["k", "j", "side"]).reset_index(drop=True)
Kc, Jc, Sc, SG, PG, Xc = D.k.values, D.j.values.astype(int), D.side.values.astype(int), D.sig24.values, D.p_gbm.values, D.x.values
REG = ((D.m_r24.values > 0).astype(int) * 2 + (D.m_r168.values > 0).astype(int))
RAW = np.c_[D.d_p_bilstm.values, D.d_p_gru.values, D.d_p_encdec.values, D.d_mom168.values * 2, D.d_mom24.values * 2, D.carry24.values.clip(-1, 1)]
RAW = np.nan_to_num(RAW).clip(-3, 3)
uk, st = np.unique(Kc, return_index=True); START = dict(zip(uk, st)); END = dict(zip(uk, np.r_[st[1:], len(Kc)]))
SEG = dict(zip(D.k.values, D.seg.values))


class Lessons:
    """Decayed memory of how a kind of trade went: value in sigma units, shrunk toward 0 when there is little experience."""
    def __init__(self, lam): self.s, self.n, self.lam = {}, {}, lam
    def add(self, key, r, w=1.0):
        self.s[key] = self.s.get(key, 0.0) * self.lam + w * r; self.n[key] = self.n.get(key, 0.0) * self.lam + w
    def get(self, key): return self.s.get(key, 0.0) / (self.n.get(key, 0.0) + 5.0)


class Brain:
    def __init__(self, learn=True):
        self.learn_on = learn
        self.w = np.zeros(1 + 1 + RAW.shape[1] + 4); self.w[1] = 1.0           # starts out trusting the slow model, nothing else
        self.coin, self.side, self.reg = Lessons(0.97), Lessons(0.995), Lessons(0.99)
        self.bar, self.streak, self.pause, self.recent = 0.52, 0, -1, []
        self.lock = {}

    def z(self, i):
        i = np.atleast_1d(i); lg = np.log(PG[i] / (1 - PG[i])) * 4
        les = np.array([[self.coin.get((Jc[a], Sc[a])), self.side.get(Sc[a]), self.reg.get((REG[a], Sc[a])),
                         (np.mean(self.recent[-20:]) - 0.5) if self.recent else 0.0] for a in i]) * (2.0 if self.learn_on else 0.0)
        return np.c_[np.ones(len(i)), lg, RAW[i], les]

    def prob(self, i): return 1 / (1 + np.exp(-(self.z(i) @ self.w)))

    def step(self, i, win, x, own):
        if not self.learn_on: return
        z = self.z(i)[0]; p = 1 / (1 + np.exp(-(z @ self.w)))
        wt = (3.0 * (1.5 if not win else 1.0)) if own else 0.15                   # own mistakes weigh the most
        self.w += 0.01 * wt * (float(win) - p) * z; self.w[1] = max(self.w[1], 0.0)
        r = float(np.clip(x, -2, 2)); wl = 3.0 if own else 0.3
        self.coin.add((Jc[i], Sc[i]), r, wl); self.side.add(Sc[i], r, wl); self.reg.add((REG[i], Sc[i]), r, wl)

    def closed(self, i, win, x, k):
        self.step(i, win, x, True)
        if not self.learn_on: return
        self.recent.append(float(win))
        if win: self.streak = 0; self.bar = max(0.50, self.bar - 0.002)
        else:
            self.streak += 1; self.bar = min(0.62, self.bar + 0.004); self.lock[Jc[i]] = k + 24
            if self.streak >= 3: self.pause = k + 12; self.streak = 0


def run(mode="brain", seed=0):
    """mode: brain | slow (top-5 of the slow model, fixed bar, no learning, fixed risk) | random (5 random candidates)"""
    B = Brain(learn=(mode == "brain")); rng = np.random.default_rng(seed)
    E = CAP_INR / INR; peak = E; pos = []; log = []; taken = set()
    K0 = int(Kc.min()); K1 = T - 1; eq = np.zeros(K1 - K0); nopen = np.zeros(K1 - K0); skipped_lot = 0; barlog = []
    for k in range(K0, K1):
        # ---- manage open positions over the bar that just started (exits at this open first)
        keep = []
        for ps in pos:
            j, s = ps["j"], ps["s"]; o = PX[k, j]
            if not np.isfinite(o): o = ps["last"]; done = "delist"; fill = o
            elif k >= ps["exp"]: done = "time"; fill = o
            else: done = None
            if done is None:
                hi = HI[k, j] if np.isfinite(HI[k, j]) else o; lo = LO[k, j] if np.isfinite(LO[k, j]) else o
                if (s > 0 and min(lo, o) <= ps["stop"]) or (s < 0 and max(hi, o) >= ps["stop"]):
                    done = "stop"; fill = (min(o, ps["stop"]) if s > 0 else max(o, ps["stop"])) * (1 - s * SLIP)
            if done is None:
                ps["fund"] += s * ps["q"] * o * FUND[k, j]; ps["last"] = o; keep.append(ps); continue
            pnl = s * ps["q"] * (fill - ps["e"]) - ps["fund"] - ps["q"] * (ps["e"] + fill) * COST[j]
            E += pnl; win = pnl > 0; x = pnl / (ps["q"] * ps["e"]) / SG[ps["i"]]
            B.closed(ps["i"], win, x, k)
            log.append(dict(k_in=ps["k"], k_out=k, sym=syms[j], side=s, p=ps["p"], notional=ps["q"] * ps["e"], pnl=pnl, R=pnl / ps["risk"], exit=done, seg=SEG.get(ps["k"]), bar=ps["bar"]))
        pos = keep
        # ---- decision instant
        if k in START:
            sl = np.arange(START[k], END[k])
            km = k - H                                                     # candidates decided 24h ago are now known: learn by watching
            if km in START and mode == "brain":
                for i in range(START[km], END[km]):
                    if i not in taken: B.step(i, Xc[i] > 0, Xc[i], False)
            if len(pos) < NPOS and E > 0:
                p = B.prob(sl) if mode != "random" else rng.random(len(sl))
                bar = B.bar if mode == "brain" else (0.52 if mode == "slow" else 0.0)
                dd = E / peak - 1; rk = RISK * (1.0 if mode != "brain" or dd > -0.05 else 0.5 if dd > -0.10 else 0.25)
                held = {ps["j"] for ps in pos}; ns = {1: sum(ps["s"] > 0 for ps in pos), -1: sum(ps["s"] < 0 for ps in pos)}
                if not (mode == "brain" and k < B.pause):
                    for a in np.argsort(-p):
                        if len(pos) >= NPOS or p[a] < bar: break
                        i = sl[a]; j, s = Jc[i], Sc[i]
                        if not TRADE_OK[j] or j in held or ns[s] >= SIDEMAX or (mode == "brain" and B.lock.get(j, -1) > k): continue
                        e = PX[k, j]; d = KS * SG[i]; lot = e * CV[j]
                        if not np.isfinite(lot): continue
                        cap = LEV * E / NPOS; nt = min(cap, rk * E / d); lots = int(nt // lot)
                        if lots < 1 and lot <= cap and lot * d <= ROUNDUP * E: lots = 1      # one whole lot if its stop risk is still acceptable
                        if lots < 1: skipped_lot += 1; continue
                        q = lots * CV[j]
                        pos.append(dict(i=i, j=j, s=s, q=q, e=e, stop=e * (1 - s * d), exp=k + H, k=k, fund=0.0, last=e, p=float(p[a]), risk=q * e * d, bar=bar))
                        held.add(j); ns[s] += 1; taken.add(i)
            barlog.append((k, B.bar))
        mtm = sum(ps["s"] * ps["q"] * (np.nan_to_num(PX[k + 1, ps["j"]], nan=ps["last"]) - ps["e"]) - ps["fund"] for ps in pos)
        eq[k - K0] = (E + mtm) * INR; peak = max(peak, E + mtm); nopen[k - K0] = len(pos)
    idx = pd.to_datetime(grid[K0 + 1:K1 + 1], unit="s")
    return pd.Series(eq, index=idx), pd.DataFrame(log), dict(skipped_lot=skipped_lot, w=B.w.tolist(), avg_open=float(nopen.mean()), bar=barlog, brain=B)


segk = D.groupby("seg").k.agg(["min", "max"])
BND = {s: (pd.to_datetime(grid[segk.loc[s, "min"]], unit="s"), pd.to_datetime(grid[segk.loc[s, "max"]], unit="s") + pd.Timedelta(hours=28)) for s in ("train", "test", "validation")}


def stats(eq, lg):
    out = {}
    for s, (a, b) in list(BND.items()) + [("all", (BND["train"][0], BND["validation"][1]))]:
        e = eq[(eq.index >= a) & (eq.index < b)]; t = lg[lg.seg == s] if s != "all" else lg
        d = e.resample("1D").last().pct_change().dropna()
        out[s] = dict(start=float(e.iloc[0]), end=float(e.iloc[-1]), ret=float(e.iloc[-1] / e.iloc[0] - 1), mdd=float((e / e.cummax() - 1).min()),
                      sharpe=float(d.mean() / d.std() * np.sqrt(365)) if d.std() > 0 else 0.0, trades=int(len(t)), win=float((t.pnl > 0).mean()) if len(t) else 0.0,
                      avgR=float(t.R.mean()) if len(t) else 0.0, stops=float((t.exit == "stop").mean()) if len(t) else 0.0, long_share=float((t.side > 0).mean()) if len(t) else 0.0)
    return out


if __name__ == "__main__":
    f = lambda m: f"Rs{m['start']:7.0f}->{m['end']:7.0f} {m['ret']:+6.1%} DD{m['mdd']:6.1%} n={m['trades']:4d} win {m['win']:.0%} R {m['avgR']:+.2f}"
    res = {}; EQ = {}
    for mode in ("brain", "slow", "random"):
        eq, lg, info = run(mode); EQ[mode] = eq; res[mode] = stats(eq, lg) | {"skipped_lot": info["skipped_lot"], "avg_open": info["avg_open"]}
        print(f"{mode:7s}| " + " | ".join(f"{s[:5]} {f(res[mode][s])}" for s in ("train", "test", "validation", "all")) + f" | open {info['avg_open']:.1f} lot-skips {info['skipped_lot']}", flush=True)
        if mode == "brain":
            lg.to_csv(OUT / f"{TAG}_trades.csv", index=False); B = info["brain"]
            names = ["bias", "slow model", "BiLSTM", "GRU", "enc-dec", "7d momentum", "24h momentum", "funding carry", "lesson coin+side", "lesson side", "lesson regime+side", "own recent win rate"]
            res["brain_weights"] = dict(zip(names, np.round(info["w"], 3).tolist())); print("  learned weights:", res["brain_weights"])
            print("  entry bar: start 0.52, mean", round(np.mean([b for _, b in info["bar"]]), 3), "end", round(info["bar"][-1][1], 3))
            print("  lesson by side (sigma units):", {s: round(B.side.get(s), 3) for s in (1, -1)})
            print("  exits:", lg.exit.value_counts().to_dict(), "| avg notional Rs", round(lg.notional.mean() * INR), "| by seg/side pnl Rs:", (lg.groupby(["seg", "side"]).pnl.sum() * INR).round(0).to_dict())
            print("  most traded:", lg.sym.value_counts().head(8).to_dict())
            res["bar_path"] = [(int(k), float(b)) for k, b in info["bar"][::30]]
    rnd = []
    for sd in range(1, 4):
        eq, lg, _ = run("random", sd); rnd.append(stats(eq, lg)["all"]); print(f"  random seed {sd}: {f(rnd[-1])}", flush=True)
    res["random_more"] = rnd
    json.dump(res, open(OUT / f"{TAG}_results.json", "w"), indent=1, default=str); pd.DataFrame(EQ).to_parquet(ROOT / f"data/{TAG}_equity.parquet")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, MUTE, GRIDC, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRIDC, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for lab, m, c, lw in (("5 random trades, no learning", "random", "#8a8983", 1.3), ("Top 5 of the daily model, no learning", "slow", "#eb6834", 1.6), ("Brain: learns from every closed trade", "brain", "#2a78d6", 2.4)):
        e = EQ[m].resample("1D").last(); ax.plot(e.index, e.values, color=c, lw=lw, label=lab, solid_capstyle="round")
        ax.annotate(f"Rs {e.iloc[-1]:,.0f}", (e.index[-1], e.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ymax = ax.get_ylim()[1]
    for s, (a, b) in BND.items():
        ax.axvline(a, color=MUTE, lw=0.8, ls=(0, (3, 3))); ax.text(a + (b - a) / 2, ymax, s.upper(), ha="center", va="bottom", fontsize=8.5, color=MUTE)
    ax.axhline(CAP_INR, color=GRIDC, lw=1, zorder=0); ax.grid(axis="y", color=GRIDC, lw=0.6); ax.set_ylabel("Account value, Rs (after fees, spread, funding)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title(f"Rs 10,000 account, at most {NPOS} positions, real lot sizes" + (f" - {COINS}" if COINS else ""), loc="left", fontsize=11.5, color=INK, pad=22); ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / f"{TAG}_equity.png", dpi=150)
