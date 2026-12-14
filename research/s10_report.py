#!/usr/bin/env python3
"""Step 10 - charts and summary numbers for the leverage-meter backtest."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "outputs"
R = pd.read_parquet(ROOT / "data/lev_bt_24.parquet"); G = pd.read_parquet(ROOT / "data/lev_gross_24.parquet")
res = json.load(open(OUT / "leverage_results_24.json")); B = {s: pd.to_datetime(v) for s, v in res["bounds"].items()}
D = pd.read_parquet(ROOT / "data/trades_24.parquet")
INK, MUTE, GRIDC, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8983"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRIDC, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
t0 = B["train"][0]
fig, ax = plt.subplots(figsize=(11, 5.6))
ser = [("Momentum, fixed 3x, no protection", "mom fixed 3x no shield", ORANGE, 1.4), ("Momentum, fixed 1x, no protection", "mom fixed 1x no shield", GREY, 1.4),
       ("Momentum, meter picks trade leverage", "mom meter shadow (l-book, m=1)", AQUA, 1.8), ("Momentum, meter + account brake + shield", "mom METER (c=1.0 picked on train)", BLUE, 2.4)]
for lab, n, c, lw in ser:
    e = (1 + R[n][R.index >= t0]).cumprod().resample("1D").last()
    ax.plot(e.index, e.values, color=c, lw=lw, label=lab, solid_capstyle="round")
    ax.annotate(f"{e.iloc[-1] - 1:+.0%}", (e.index[-1], e.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_yscale("log"); ax.set_yticks([0.1, 0.25, 0.5, 1, 1.5]); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x")); ax.minorticks_off()
ymax = ax.get_ylim()[1]
for s, (a, b) in B.items():
    ax.axvline(a, color=MUTE, lw=0.8, ls=(0, (3, 3))); ax.text(a + (b - a) / 2, ymax, s.upper(), ha="center", va="bottom", fontsize=8.5, color=MUTE)
ax.axhline(1, color=GRIDC, lw=1, zorder=0); ax.grid(axis="y", color=GRIDC, lw=0.6); ax.set_ylabel("Growth of 1 (log scale), net of fees, spread, funding, liquidations")
ax.set_title("7-day momentum: fixed leverage vs the probability meter", loc="left", fontsize=11.5, color=INK, pad=22); ax.legend(frameon=False, loc="lower left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "leverage_meter_equity.png", dpi=150); plt.close(fig)

# reliability: what the meter said vs what happened, test + validation
M = D[D.p.notna() & D.seg.isin(["test", "validation"])]
q = pd.qcut(M.p, 12, duplicates="drop"); g = M.groupby(q, observed=True).agg(p=("p", "mean"), won=("y", "mean"), g=("g", "mean"), n=("y", "size"))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
axs[0].plot([0.38, 0.62], [0.38, 0.62], color=GRIDC, lw=1.2); axs[0].plot(g.p, g.won, color=BLUE, lw=2, marker="o", ms=6)
axs[0].set_xlabel("Meter reading: probability the trade ends in profit"); axs[0].set_ylabel("Share that actually ended in profit")
axs[0].set_title("Is the meter calibrated? (test + validation)", loc="left", fontsize=11, color=INK)
axs[1].bar(range(len(g)), g.g * 1e4, color=BLUE, width=0.7); axs[1].axhline(0, color=MUTE, lw=0.8)
axs[1].set_xticks(range(len(g))); axs[1].set_xticklabels([f"{v:.2f}" for v in g.p], fontsize=8); axs[1].set_xlabel("Meter reading (12 equal groups of trades)")
axs[1].set_ylabel("Average net profit per trade, bps of notional"); axs[1].set_title("Does a higher reading pay more?", loc="left", fontsize=11, color=INK)
for a in axs: a.grid(axis="y", color=GRIDC, lw=0.6)
fig.tight_layout(); fig.savefig(OUT / "meter_reliability.png", dpi=150); plt.close(fig)
print(g.round(4).to_string())
L = (D.lamK / D.sig24).clip(upper=10); Lm = L[D.p.notna()]
print("per-trade Kelly leverage: share 0 =", (Lm == 0).mean().round(3), "quantiles 50/90/99/max", Lm.quantile([.5, .9, .99, 1]).round(2).tolist(), "share >=3x", (Lm >= 3).mean().round(4), "share at 10x", (Lm >= 10).mean().round(5))
am = pd.read_csv(ROOT / "data/account_mult.csv", index_col=0).iloc[:, 0]; print("account multiplier quantiles", am.quantile([.25, .5, .75, .95, 1]).round(2).tolist(), "share zero", (am == 0).mean().round(2))
print("gross max by book", G.max().round(2).to_dict())
for sl in ("mom", "mom2", "rnn"):
    m = D[(D.sleeve == sl) & D.p.notna()]; print(sl, "side win/g_bps", m.groupby(["seg", "side"]).g_nostop.mean().mul(1e4).round(1).to_dict())
print("worst single trades (short side, no stop):", D.nsmallest(5, "g_nostop")[["k", "j", "side", "sleeve", "g_nostop"]].to_dict("records"))
