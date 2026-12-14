#!/usr/bin/env python3
"""Step 7 - backtest of the online recurrent learner on the 60/30/10 split, and comparison with backtest 1."""
import json, glob, warnings
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
A = np.load(ROOT / "data/arrays.npz"); grid = A["grid"]
daily = lambda x: (1 + x).resample("1D").prod() - 1


def met(h):
    if len(h) < 48: return None
    d = daily(h); eq = (1 + h).cumprod(); dd = (eq / eq.cummax() - 1).min(); yrs = len(h) / 8760
    return dict(total_return=float(eq.iloc[-1] - 1), ann_return=float(eq.iloc[-1] ** (1 / yrs) - 1), ann_vol=float(d.std() * np.sqrt(365)),
                sharpe=float(d.mean() / d.std() * np.sqrt(365)) if d.std() > 0 else 0.0, max_drawdown=float(dd), days=int(len(d)))


Pr = pd.read_parquet(ROOT / "data/preds_rnn.parquet", columns=["k", "seg", "p_rnn", "p_bilstm", "p_gru", "p_encdec", "y_z"])
segk = Pr.groupby("seg").k.agg(["min", "max"])
bounds = {s: (pd.to_datetime(grid[segk.loc[s, "min"]], unit="s"), pd.to_datetime(grid[segk.loc[s, "max"]], unit="s") + pd.Timedelta(hours=4))
          for s in ("train", "test", "validation")}
RN = {Path(f).stem: pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/bt_rnn/*.parquet"))}
WF = {Path(f).stem: pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/bt/*.parquet")) if "trades" not in f and "perm" not in f}
cut = lambda df, s: df.net[(df.index >= bounds[s][0]) & (df.index < bounds[s][1])]

res = {"split": {s: [str(a)[:10], str(b)[:10]] for s, (a, b) in bounds.items()}}
# realised rank-IC of the brain and of each expert, by segment (labelled rows only)
L = Pr[Pr.y_z.notna()]
ic = {c: L.groupby("k").apply(lambda g: g[c].rank().corr(g.y_z.rank())) for c in ("p_rnn", "p_bilstm", "p_gru", "p_encdec")}
seg_k = L.groupby("k").seg.first()
res["rnn_rank_ic"] = {c: {s: float(v[seg_k == s].mean()) for s in bounds} for c, v in ic.items()}
names = {"base": "Online RNN brain (BiLSTM+GRU+enc-dec)", "alpha-bilstm": "BiLSTM expert alone", "alpha-gru": "GRU expert alone",
         "alpha-encdec": "Encoder-decoder expert alone", "lam-4.0": "RNN brain, strict no-trade band (lambda=4)",
         "carry-True": "RNN brain + funding carry", "carry-True_lam-4.0": "RNN brain + carry, lambda=4"}
res["split_backtest"] = {names.get(n, n): {s: met(cut(r, s)) for s in bounds} | {"all": met(r.net)} for n, r in RN.items()}
wfn = {"base": "Backtest 1: walk-forward LightGBM+TCN (as specified)", "alpha-lgb_lam-4.0_topn-25": "Backtest 1 best variant in hindsight",
       "alpha-mom": "Naive 7-day momentum (no ML)", "regime-False": "Backtest 1 without regime scaling"}
res["backtest1_same_windows"] = {lab: {s: met(cut(WF[n], s)) for s in bounds} | {"all": met(WF[n].net)} for n, lab in wfn.items() if n in WF}
json.dump(res, open(OUT / "comparison.json", "w"), indent=1)

# ---------------- table
rows = []
for grp in ("split_backtest", "backtest1_same_windows"):
    for lab, d in res[grp].items():
        r = {"strategy": lab}
        for s in ("train", "test", "validation"):
            m = d[s]; r[s + " ret"] = f"{m['total_return']:+.1%}" if m else "n/a"; r[s + " Sharpe"] = f"{m['sharpe']:+.2f}" if m else "n/a"
        rows.append(r)
tab = pd.DataFrame(rows); tab.to_csv(OUT / "comparison_table.csv", index=False)
print(tab.to_string(index=False)); print(json.dumps(res["rnn_rank_ic"], indent=1)); print(res["split"])

# ---------------- chart: both backtests on one axis, rebased to 1 at the start of the TEST segment
INK, MUTE, GRIDC, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRIDC, "axes.labelcolor": MUTE, "xtick.color": MUTE,
                     "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})
fig, ax = plt.subplots(figsize=(11, 5.6))
t0 = WF["base"].index[0]
ser = [("Online RNN brain (60/30/10 split)", RN["base"].net, BLUE, 2.4), ("Backtest 1: walk-forward LightGBM+TCN", WF["base"].net, ORANGE, 1.8)]
if "alpha-mom" in WF: ser.append(("Naive 7-day momentum, no ML", WF["alpha-mom"].net, AQUA, 1.4))
ends = []
for lab, x, c, lw in ser:
    e = (1 + x[x.index >= t0]).cumprod().resample("1D").last()
    ax.plot(e.index, e.values, color=c, lw=lw, label=lab, solid_capstyle="round"); ends.append((e.iloc[-1], lab, e.index[-1]))
for (v, lab, x), dy in zip(sorted(ends), (-8, 0, 8)):
    ax.annotate(f"{v - 1:+.0%}", (x, v), xytext=(6, dy if len(ends) > 2 and abs(sorted(ends)[1][0] - v) < 0.03 else 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ymin, ymax = ax.get_ylim()
for s, (a, b) in bounds.items():
    a2 = max(a, t0)
    if b <= t0: continue
    ax.axvline(a2, color=MUTE, lw=0.8, ls=(0, (3, 3)))
    ax.text(a2 + (b - a2) / 2, ymax, {"train": "TRAIN (60%)", "test": "TEST (30%)", "validation": "VALIDATION (10%)"}[s] + ("" if a >= t0 else " - shown from Jan 2025"),
            ha="center", va="bottom", fontsize=8.5, color=MUTE)
ax.axhline(1, color=GRIDC, lw=1, zorder=0); ax.grid(axis="y", color=GRIDC, lw=0.6)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}x")); ax.set_ylabel("Growth of 1, net of fees, spread and funding")
ax.set_title("Backtest 1 (monthly walk-forward) vs backtest 2 (trade-by-trade online recurrent learner)", loc="left", fontsize=11.5, color=INK, pad=24)
ax.legend(frameon=False, loc="lower left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "split_vs_walkforward.png", dpi=150); plt.close(fig)

# full-history equity curve of the online learner with segment shading
fig, ax = plt.subplots(figsize=(11, 4.8))
e = (1 + RN["base"].net).cumprod().resample("1D").last(); g = (1 + RN["base"].gross + RN["base"].fund).cumprod().resample("1D").last()
ax.plot(g.index, g.values, color="#8a8983", lw=1.2, label="Before trading costs"); ax.plot(e.index, e.values, color=BLUE, lw=2.2, label="Net of all costs")
ymax = ax.get_ylim()[1]
for s, (a, b) in bounds.items():
    ax.axvline(a, color=MUTE, lw=0.8, ls=(0, (3, 3)))
    m = res["split_backtest"][names["base"]][s]
    ax.text(a + (b - a) / 2, ymax, s.upper() + chr(10) + f"{m['total_return']:+.1%}, Sharpe {m['sharpe']:+.1f}", ha="center", va="bottom", fontsize=8, color=MUTE)
ax.axhline(1, color=GRIDC, lw=1, zorder=0); ax.grid(axis="y", color=GRIDC, lw=0.6); ax.legend(frameon=False, loc="lower left", fontsize=9)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}x")); ax.set_ylabel("Growth of 1")
ax.set_title("Backtest 2 - online recurrent brain learning trade by trade across the 60/30/10 split", loc="left", fontsize=11.5, color=INK, pad=34)
fig.tight_layout(); fig.savefig(OUT / "split_equity_curve.png", dpi=150); plt.close(fig)
