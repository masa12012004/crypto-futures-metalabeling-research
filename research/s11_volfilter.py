#!/usr/bin/env python3
"""Step 11 - trade only the 10 most volatile perps of the past 24h (among the 40 most liquid), 1x, meter veto >= 0.47 / 0.50.
Longs and shorts both allowed; entries stack (a new 24h trade may open every 4h in the same coin, and each proposer may enter)."""
import sys; sys.argv = ["x", "24"]; sys.path.insert(0, __file__.rsplit("s11", 1)[0])
import s9_leverage_bt as S, numpy as np, pandas as pd, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = S.A; r1 = pd.DataFrame(A["r1"]); vol24 = r1.rolling(24, min_periods=18).std().shift(1).values      # bars k-24 .. k-1
vol24 = np.where(A["rank"] <= 40, vol24, np.nan)
vrank = pd.DataFrame(-vol24).rank(axis=1).values                                                    # 1 = most volatile
D = S.D; D["vrank"] = vrank[D.k.values, D.j.values.astype(int)]
f = lambda m: "n/a" if m is None else f"{m['ret']:+7.1%} Sh{m['sharpe']:+5.2f} DD{m['mdd']:6.1%} lev{m['gross']:4.2f}"
R = {}; res = {}
def run(name, sls, thr, top=10, shield=False):
    Dp = D[D.sleeve.isin(sls)].reset_index(drop=True)
    ok = (Dp.p.values >= thr) & ((Dp.vrank.values <= top) if top else True)
    frac = 1.0 / (6 * (top or 16) * len(sls))                 # all slots full at 1x = account 1x
    df = S.simulate(Dp, ok * 1.0, len(sls), shield=shield, frac=frac if top else None)
    R[name] = df; res[name] = {s: S.met(df, *S.BND[s]) for s in S.BND} | {"all": S.met(df, S.BND["train"][0], S.BND["validation"][1]), "liq": df.attrs["nliq"], "stops": df.attrs["nstop"],
                               "trades": int(ok.sum()), "long_share": float((Dp.side.values[ok] > 0).mean())}
    print(f"{name:40s}| " + " | ".join(f(res[name][s]) for s in ("train", "test", "validation", "all")) + f" | trades {ok.sum()} long {res[name]['long_share']:.0%} liq {df.attrs['nliq']} stop {df.attrs['nstop']}", flush=True)
for thr in (0.47, 0.50):
    run(f"momentum, all 40 coins, meter>={thr}", ["mom"], thr, top=None)
    run(f"momentum, top-10 volatile, meter>={thr}", ["mom"], thr)
    run(f"momentum, top-10 vol, meter>={thr}, stops", ["mom"], thr, shield=True)
    run(f"3 proposers, top-10 volatile, meter>={thr}", ["mom", "mom2", "rnn"], thr)
run("momentum, top-10 volatile, no meter", ["mom"], 0.0)
json.dump(res, open(S.OUT / "volfilter_results.json", "w"), indent=1)
INK, MUTE, GRIDC, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRIDC, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
ser = [("Top-10 volatile, no meter", "momentum, top-10 volatile, no meter", "#8a8983", 1.3), ("All 40 coins, meter >= 0.47", "momentum, all 40 coins, meter>=0.47", "#1baf7a", 1.5),
       ("Top-10 volatile, meter >= 0.47", "momentum, top-10 volatile, meter>=0.47", "#2a78d6", 2.4), ("Top-10 volatile, meter >= 0.50", "momentum, top-10 volatile, meter>=0.5", "#eb6834", 2.0)]
fig, ax = plt.subplots(figsize=(11, 5.6)); t0 = S.BND["train"][0]
for lab, n, c, lw in ser:
    e = (1 + R[n].net[R[n].index >= t0]).cumprod().resample("1D").last(); ax.plot(e.index, e.values, color=c, lw=lw, label=lab, solid_capstyle="round")
    ax.annotate(f"{e.iloc[-1] - 1:+.0%}", (e.index[-1], e.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_yscale("log"); tk = [0.25, 0.5, 1, 2, 4]; ax.set_yticks(tk); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x")); ax.minorticks_off()
ymax = ax.get_ylim()[1]
for s, (a, b) in S.BND.items():
    ax.axvline(a, color=MUTE, lw=0.8, ls=(0, (3, 3))); ax.text(a + (b - a) / 2, ymax, s.upper(), ha="center", va="bottom", fontsize=8.5, color=MUTE)
ax.axhline(1, color=GRIDC, lw=1, zorder=0); ax.grid(axis="y", color=GRIDC, lw=0.6); ax.set_ylabel("Growth of 1 (log scale), net of fees, spread, funding, liquidations")
ax.set_title("7-day momentum at 1x, traded only in the 10 most volatile perps of the past 24h", loc="left", fontsize=11.5, color=INK, pad=22); ax.legend(frameon=False, loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig(S.OUT / "volfilter_equity.png", dpi=150)
pd.DataFrame({n: r.net for n, r in R.items()}).to_parquet(S.ROOT / "data/volfilter_bt.parquet")
