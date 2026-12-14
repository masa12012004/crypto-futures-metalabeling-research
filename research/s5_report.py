#!/usr/bin/env python3
"""Step 5 - statistics, validation gates and charts for the walk-forward backtest."""
import json, glob, itertools, warnings
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
BT, OUT = ROOT / "data" / "bt", ROOT / "outputs"
OUT.mkdir(exist_ok=True)
A = np.load(ROOT / "data/arrays.npz")
grid, syms = A["grid"], A["symbols"]
rng = np.random.default_rng(11)
daily = lambda x: (1 + x).resample("1D").prod() - 1


def metrics(h):
    d = daily(h); eq = (1 + h).cumprod(); yrs = len(h) / 8760
    dd = eq / eq.cummax() - 1
    return dict(total_return=eq.iloc[-1] - 1, cagr=eq.iloc[-1] ** (1 / yrs) - 1, ann_vol=d.std() * np.sqrt(365),
                sharpe=d.mean() / d.std() * np.sqrt(365), sortino=d.mean() / d[d < 0].std() * np.sqrt(365),
                max_drawdown=dd.min(), calmar=(eq.iloc[-1] ** (1 / yrs) - 1) / abs(dd.min()),
                pct_pos_days=(d > 0).mean(), worst_day=d.min(), best_day=d.max(), skew=d.skew(), kurt=d.kurt())


def boot_sharpe(d, reps=5000, mean_block=10):
    """Stationary (Politis-Romano) block bootstrap of the annualised Sharpe ratio."""
    x = d.values; n = len(x); out = np.empty(reps)
    for r in range(reps):
        idx = np.empty(n, int); i = rng.integers(n)
        for t in range(n):
            idx[t] = i
            i = rng.integers(n) if rng.random() < 1 / mean_block else (i + 1) % n
        s = x[idx]; out[r] = s.mean() / s.std() * np.sqrt(365)
    return out


def pbo_cscv(M, S=10):
    """Probability of backtest overfitting (Bailey et al.), combinatorially-symmetric CV on a days x configs matrix."""
    blocks = np.array_split(np.arange(len(M)), S); lam = []
    for comb in itertools.combinations(range(S), S // 2):
        i_s = np.concatenate([blocks[b] for b in comb]); o_s = np.concatenate([blocks[b] for b in range(S) if b not in comb])
        sh = lambda X: X.mean(0) / X.std(0)
        best = np.argmax(sh(M[i_s])); r = stats.rankdata(sh(M[o_s]))[best] / (M.shape[1] + 1)
        lam.append(np.log(r / (1 - r)))
    lam = np.array(lam)
    return (lam <= 0).mean(), lam


def deflated_sharpe(d, trial_sharpes_daily):
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014): P(true SR > 0) after N trials, skew, kurtosis."""
    sr = d.mean() / d.std(); n = len(d); N = len(trial_sharpes_daily); v = np.var(trial_sharpes_daily, ddof=1)
    em = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    den = np.sqrt(1 - d.skew() * sr + (d.kurt() + 2) / 4 * sr ** 2)
    return stats.norm.cdf((sr - sr0) * np.sqrt(n - 1) / den), sr0 * np.sqrt(365)


R = {Path(f).stem: pd.read_parquet(f) for f in glob.glob(str(BT / "*.parquet")) if "trades" not in f}
base = R["base"]; h = base.net; idx = base.index
k0 = int(np.searchsorted(grid, idx[0].timestamp()))
res = {"period": [str(idx[0]), str(idx[-1])], "hours": len(h)}
res["strategy_net"] = metrics(h)
res["strategy_gross_before_costs"] = metrics(base.gross + base.fund)
btc_j = int(np.where(syms == "BTCUSD")[0][0])
btc = pd.Series(np.nan_to_num(A["ret_oo"][k0:k0 + len(h), btc_j]), idx)
_in = A["rank"][k0:k0 + len(h)] <= 30
mk = pd.Series(np.nanmean(np.where(_in, np.nan_to_num(A["ret_oo"][k0:k0 + len(h)]), np.nan), axis=1), idx).fillna(0)   # hourly-rebalanced EW of the 30 most liquid
res["btc_buy_hold"], res["equal_weight_top30_long"] = metrics(btc), metrics(mk)
d = daily(h); db = daily(btc)
res["exposure"] = dict(avg_gross=base.gross_exp.mean(), avg_abs_net=base.net_exp.abs().mean(), avg_positions=base.npos.mean(),
                       turnover_per_day=base.turn.sum() / (len(h) / 24), avg_holding_days=base.gross_exp.mean() / (base.turn.sum() / (len(h) / 24) / 2 + 1e-12),
                       cost_drag_ann=base.cost.sum() / (len(h) / 8760), funding_pnl_ann=base.fund.sum() / (len(h) / 8760),
                       beta_to_btc=np.cov(d, db)[0, 1] / db.var(), corr_to_btc=d.corr(db), corr_to_ew_market=d.corr(daily(mk)))
bs = boot_sharpe(d)
res["bootstrap"] = dict(sharpe_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p_sharpe_le_0=float((bs <= 0).mean()))
res["by_quarter"] = {str(k): float(v) for k, v in ((1 + h).groupby(h.index.to_period("Q")).prod() - 1).items()}

# ---- family of variants -> PBO + deflated Sharpe
NAIVE = ("alpha-rev", "alpha-lowvol", "alpha-simple", "alpha-mom")
fam = {n: r for n, r in R.items() if not n.startswith(("perm", "cmult", "neutral")) and n not in NAIVE}
BEST = max(fam, key=lambda n: metrics(fam[n].net)["sharpe"])
res["best_variant_in_hindsight"] = dict(name=BEST, **{k: float(v) for k, v in metrics(fam[BEST].net).items()})
if len(fam) > 4:
    M = np.column_stack([daily(r.net).reindex(d.index).fillna(0).values for r in fam.values()])
    pbo, lam = pbo_cscv(M)
    dsr, sr0 = deflated_sharpe(d, M.mean(0) / M.std(0))
    res["overfitting"] = dict(n_variants=len(fam), pbo=float(pbo), deflated_sharpe_prob=float(dsr), expected_max_sharpe_under_null=float(sr0),
                              variant_sharpes={n: float(metrics(r.net)["sharpe"]) for n, r in sorted(fam.items())})
perm = {n: metrics(r.net)["sharpe"] for n, r in R.items() if n.startswith("perm")}
if perm:
    ps = np.array(list(perm.values()))
    res["permutation_null"] = dict(n=len(ps), mean=float(ps.mean()), max=float(ps.max()), tested_variant="alpha-lgb_lam-4.0_topn-25", tested_sharpe=float(metrics(R["alpha-lgb_lam-4.0_topn-25"].net)["sharpe"]),
                                   p_value=float((1 + (ps >= metrics(R["alpha-lgb_lam-4.0_topn-25"].net)["sharpe"]).sum()) / (1 + len(ps))))
abl = {n: R[n] for n in R if n in ("alpha-rev", "alpha-lowvol", "alpha-simple", "alpha-mom", "neutral-False")}
res["ablation"] = {n: {k: float(metrics(r.net)[k]) for k in ("sharpe", "cagr", "max_drawdown")} for n, r in abl.items()}
cs = {float(n.split("-")[1]): R[n] for n in R if n.startswith("cmult")}; cs[1.0] = base
res["cost_sensitivity"] = {str(m): {k: float(metrics(r.net)[k]) for k in ("sharpe", "cagr")} for m, r in sorted(cs.items())}

# ---- realised out-of-sample information coefficients
P = pd.read_parquet(ROOT / "data/preds.parquet"); P = P[P.y_s.notna()]
P["ens"] = 0.5 * P.p_lgb + 0.5 * P.p_tcn
icf = {}
for c in ("p_lgb", "p_tcn", "ens"):
    ic = P.groupby("k").apply(lambda g: g[c].rank().corr(g.y_s.rank()))
    icf[c] = ic
    nind = len(ic) / 6                                     # 24h labels on a 4h grid -> ~1/6 independent
    res.setdefault("oos_ic", {})[c] = dict(mean=float(ic.mean()), t_stat=float(ic.mean() / ic.std() * np.sqrt(nind)), pct_pos=float((ic > 0).mean()))
fold_of = P.groupby("k").fold.first()
fold_ic = pd.DataFrame(icf).groupby(fold_of).mean()
res["oos_ic_by_fold_ens"] = [float(x) for x in fold_ic.ens]

# ---- regime-conditional performance (filtered HMM state at the decision instant)
hm = P.groupby("k")[["hmm0", "hmm1", "hmm2"]].first()
st = pd.Series(hm.values.argmax(1), pd.to_datetime(grid[hm.index.values], unit="s")).reindex(idx, method="ffill")
res["by_regime"] = {["calm", "normal", "turbulent"][int(s)]: dict(share=float((st == s).mean()), ann_return=float(h[st == s].mean() * 8760),
                    sharpe=float(h[st == s].mean() / h[st == s].std() * np.sqrt(8760))) for s in sorted(st.dropna().unique())}

# ---- extreme value theory: generalised Pareto tail of hourly losses (Cheng et al. 2021)
loss = -h.values; u = np.quantile(loss, 0.95); exc = loss[loss > u] - u
xi, _, be = stats.genpareto.fit(exc, floc=0)
q = 0.999; var = u + be / xi * (((1 - q) / 0.05) ** (-xi) - 1); es = (var + be - xi * u) / (1 - xi)
res["evt_hourly"] = dict(threshold=float(u), gpd_shape_xi=float(xi), gpd_scale=float(be), var_999=float(var), es_999=float(es),
                         gaussian_var_999=float(stats.norm.ppf(q) * h.std()), worst_hour=float(loss.max()))

# ---- execution realism on the last 90 days using the 1-minute tape
tf = BT / "trades_last90.parquet"
if tf.exists():
    tr = pd.read_parquet(tf); PX = A["PX"]; rows = []
    for j, g in tr.groupby("j"):
        f = ROOT / "data" / "ohlcv_1m" / f"{syms[j]}.csv"
        if not f.exists(): continue
        m = pd.read_csv(f, usecols=["time", "open", "close"]).set_index("time")
        for k, dw in zip(g.k.values, g.dw.values):
            t = int(grid[k]); p0 = PX[k, j]
            w5 = m.close.reindex(range(t, t + 300, 60)).dropna()
            p1 = m.open.get(t + 60, np.nan)
            if np.isfinite(p1) and len(w5) and np.isfinite(p0):
                rows.append((k, dw, np.sign(dw) * (p1 / p0 - 1), np.sign(dw) * (w5.mean() / p0 - 1)))
    if rows:
        e = pd.DataFrame(rows, columns=["k", "dw", "slip1m", "slip5m"]); days = (e.k.max() - e.k.min()) / 24
        res["execution_check_1m"] = dict(n_fills=len(e), days=float(days),
            delay_1min_cost_bps_per_turnover=float((e.dw.abs() * e.slip1m).sum() / e.dw.abs().sum() * 1e4),
            twap_5min_cost_bps_per_turnover=float((e.dw.abs() * e.slip5m).sum() / e.dw.abs().sum() * 1e4),
            delay_1min_drag_ann=float((e.dw.abs() * e.slip1m).sum() / days * 365),
            twap_5min_drag_ann=float((e.dw.abs() * e.slip5m).sum() / days * 365))

json.dump(res, open(OUT / "metrics.json", "w"), indent=1, default=float)
eqdf = pd.DataFrame({"strategy_net": (1 + h).cumprod(), "strategy_before_costs": (1 + base.gross + base.fund).cumprod(),
                     "btc_buy_hold": (1 + btc).cumprod(), "ew_market_long": (1 + mk).cumprod(), "gross_exposure": base.gross_exp})
eqdf.resample("1h").last().to_csv(OUT / "equity_curve.csv")

# =========================================================== charts
INK, MUTE, GRIDC, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8983"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRIDC, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
E = eqdf.resample("1D").last()
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.08))
series = [("strategy_before_costs", "Strategy before costs", GRAY, 1.2), ("btc_buy_hold", "BTC buy & hold", ORANGE, 1.4),
          ("ew_market_long", "Equal-weight top-30 perps, long", AQUA, 1.4), ("strategy_net", "Strategy, net of all costs", BLUE, 2.4)]
for col, lab, colr, lw in series:
    a1.plot(E.index, E[col], color=colr, lw=lw, label=lab, solid_capstyle="round")
    a1.annotate(f"{lab}  {E[col].iloc[-1] - 1:+.0%}", (E.index[-1], E[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=INK)
a1.set_yscale("log"); a1.axhline(1, color=GRIDC, lw=1, zorder=0)
a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x")); a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a1.grid(axis="y", color=GRIDC, lw=0.6); a1.set_ylabel("Growth of 1 (log scale)")
m = res["strategy_net"]
a1.set_title("Walk-forward out-of-sample equity curve - market-neutral crypto-perp selection strategy (Delta Exchange India)",
             loc="left", fontsize=11.5, color=INK, pad=22)
a1.text(0, 1.03, f"Net: CAGR {m['cagr']:+.1%} | Sharpe {m['sharpe']:.2f} | vol {m['ann_vol']:.1%} | max drawdown {m['max_drawdown']:.1%}"
        f" | {idx[0]:%b %Y} - {idx[-1]:%b %Y}, every model trained only on data preceding its test month",
        transform=a1.transAxes, fontsize=9, color=MUTE)
a1.legend(frameon=False, loc="lower left", fontsize=9)
dd = E.strategy_net / E.strategy_net.cummax() - 1
a2.fill_between(dd.index, dd.values, 0, color=BLUE, alpha=0.25, lw=0); a2.plot(dd.index, dd.values, color=BLUE, lw=1)
a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0)); a2.set_ylabel("Net drawdown"); a2.grid(axis="y", color=GRIDC, lw=0.6)
fig.subplots_adjust(right=0.80, left=0.08, top=0.90, bottom=0.06)
fig.savefig(OUT / "equity_curve.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(2, 2, figsize=(11, 7.4)); ax = ax.ravel()
c = res["cost_sensitivity"]; xs = list(c)
ax[0].bar(xs, [c[x]["sharpe"] for x in xs], color=BLUE, width=0.6); ax[0].axhline(0, color=MUTE, lw=0.8)
for i, x in enumerate(xs): ax[0].text(i, c[x]["sharpe"], f"{c[x]['sharpe']:.2f}", ha="center", va="bottom" if c[x]["sharpe"] >= 0 else "top", fontsize=9, color=INK)
ax[0].set_title("Net Sharpe vs cost multiplier (1.0 = modelled fees + spread)", loc="left", fontsize=10, color=INK)
if perm:
    ax[1].hist(ps, bins=12, color=GRAY, edgecolor=SURF); bsr = res["permutation_null"]["tested_sharpe"]; ax[1].axvline(bsr, color=BLUE, lw=2.4)
    ax[1].text(bsr, ax[1].get_ylim()[1] * 0.92, " best variant", color=INK, fontsize=9)
ax[1].set_title("Permutation null: best variant vs signals reassigned across coins", loc="left", fontsize=10, color=INK)
fi = res["oos_ic_by_fold_ens"]
ax[2].bar(range(len(fi)), fi, color=BLUE, width=0.7); ax[2].axhline(0, color=MUTE, lw=0.8)
ax[2].set_title("Realised out-of-sample rank IC of the ensemble, by test month", loc="left", fontsize=10, color=INK); ax[2].set_xlabel("walk-forward fold")
ab = {"ML ensemble (strategy)": m["sharpe"], **{{"alpha-rev": "24h reversal only", "alpha-lowvol": "Low-vol only", "alpha-simple": "Hand-built 4-factor",
      "alpha-mom": "7d momentum only", "neutral-False": "Ensemble, not neutralised"}[n]: v["sharpe"] for n, v in res["ablation"].items()}}
if "overfitting" in res:
    vs = res["overfitting"]["variant_sharpes"]
    for n, lab in (("alpha-lgb_lam-2.0_topn-40", "LightGBM only"), ("alpha-tcn_lam-2.0_topn-40", "TCN only")):
        if n in vs: ab[lab] = vs[n]
names = list(ab); ax[3].barh(names[::-1], [ab[n] for n in names[::-1]], color=[BLUE if "strategy" in n else GRAY for n in names[::-1]], height=0.6)
for i, n in enumerate(names[::-1]): ax[3].text(ab[n], i, f" {ab[n]:.2f}", va="center", ha="left" if ab[n] >= 0 else "right", fontsize=9, color=INK)
ax[3].axvline(0, color=MUTE, lw=0.8); ax[3].set_title("Net Sharpe: does each layer earn its increment?", loc="left", fontsize=10, color=INK)
for a in ax: a.grid(axis="both", color=GRIDC, lw=0.5); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT / "diagnostics.png", dpi=150); plt.close(fig)
print(json.dumps(res, indent=1, default=float))
