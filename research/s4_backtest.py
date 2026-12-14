#!/usr/bin/env python3
"""Step 4 - portfolio construction + event-driven hourly backtest on the out-of-sample predictions.

Every 4 hours, on the liquid tradable set, solve the convex programme

    maximise    alpha' w  -  lambda * c' |w - w_prev|                 (expected 24h edge minus trading cost)
    subject to  || L' w ||_2 <= s_t          (ex-ante 24h volatility budget, L L' = Sigma)
                1' w = 0,  beta' w = 0       (dollar- and market-beta-neutral)
                |w_i| <= u,  ||w||_1 <= G    (name cap, gross leverage cap)

The L1 turnover term IS the cost-aware execution filter of Bysik & Slepaczuk (2026): its KKT conditions give a
no-trade band - a weight moves only if its marginal alpha exceeds lambda x cost.

Costs: taker fee 5 bps + 18% GST, half the quoted spread per symbol, hourly funding on signed notional.
"""
import os, sys, json, warnings, itertools, time
import numpy as np, pandas as pd, cvxpy as cp
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "bt"; OUT.mkdir(exist_ok=True)
STEP, NMAX = 4, 40
FEE = 0.0005 * 1.18

BASE = dict(alpha="ens", lam=2.0, topn=40, vol=0.20, gross=2.0, cap=0.15, regime=True, cmult=1.0, perm=None,
            neutral=True, carry=False, log_trades=False)

A = np.load(ROOT / "data/arrays.npz")
grid, syms = A["grid"], A["symbols"]
PX, RET, FUND, BETA, SIG, ISIG, R1 = A["PX"], A["ret_oo"], A["funding"], A["beta"], A["sig"], A["isig"], A["r1"]
T, N = PX.shape
snap = pd.read_csv(ROOT / "data/ticker_snapshot.csv").set_index("symbol").spread_bps
HALF = np.array([max(snap.get(s, 20.0) / 2, 0.5) / 1e4 for s in syms])        # half-spread; 10 bps if unknown (delisted)
SRC = os.environ.get("BT_SRC", "wf")                     # "wf" = walk-forward LightGBM+TCN, "rnn" = online recurrent learner
fx = pd.read_parquet(ROOT / "data/features.parquet", columns=["k", "j", "res24", "lisig", "peer24", "r2m", "mom168"])
if SRC == "wf":
    P = pd.read_parquet(ROOT / "data/preds.parquet")
    FL = pd.DataFrame(json.load(open(ROOT / "data/foldlog.json"))).set_index("fold")
    P["ic_use"] = P.fold.map((0.5 * FL.val_ic_ens.clip(lower=0)).clip(upper=0.05))   # Grinold: alpha = IC x vol x score, IC shrunk 50%
    P["ens"] = 0.5 * P.p_lgb + 0.5 * P.p_tcn
    P["lgb"], P["tcn"] = P.p_lgb, P.p_tcn
else:
    P = pd.read_parquet(ROOT / "data/preds_rnn.parquet")
    OUT = ROOT / "data" / "bt_rnn"; OUT.mkdir(exist_ok=True)
    P["ic_use"], P["hmm2"] = P.ic, 0.0
    P["rnn"], P["bilstm"], P["gru"], P["encdec"] = P.p_rnn, P.p_bilstm, P.p_gru, P.p_encdec
    BASE.update(alpha="rnn", regime=False)
P = P.merge(fx, on=["k", "j"], how="left")
P["rev"] = -P.res24                                      # naive 24h residual reversal            (Kakushadze)
P["lowvol"] = -P.lisig                                   # naive low-idiosyncratic-vol
P["simple"] = (-P.res24 - P.lisig + P.peer24 + P.r2m) / 4  # hand-built 4-factor composite ("simple first")
P["mom"] = P.mom168                                      # naive 7d momentum
GROUPS = {k: g for k, g in P.groupby("k")}
K0, K1 = int(P.k.min()), T - 1


def build_problem(G):
    w = cp.Variable(NMAX)
    par = dict(alpha=cp.Parameter(NMAX), w0=cp.Parameter(NMAX), kap=cp.Parameter(NMAX, nonneg=True),
               Lt=cp.Parameter((NMAX, NMAX)), ub=cp.Parameter(NMAX, nonneg=True), beta=cp.Parameter(NMAX),
               s=cp.Parameter(nonneg=True), neu=cp.Parameter(nonneg=True))
    cons = [cp.norm(par["Lt"] @ w, 2) <= par["s"], cp.abs(w) <= par["ub"], cp.norm1(w) <= G,
            par["neu"] * cp.sum(w) == 0, par["beta"] @ w == 0]
    prob = cp.Problem(cp.Maximize(par["alpha"] @ w - par["kap"] @ cp.abs(w - par["w0"])), cons)
    return prob, w, par


def run(cfg):
    c = dict(BASE); c.update(cfg)
    prob, wv, par = build_problem(c["gross"])
    rng = np.random.default_rng(c["perm"]) if c["perm"] is not None else None
    pmap = rng.permutation(N) if rng is not None else None
    cost_i = (FEE + HALF) * c["cmult"]
    w = np.zeros(N); eq = 1.0
    rec = np.zeros((K1 - K0, 8)); trades = []
    for k in range(K0, K1):
        tc = 0.0; turn = 0.0
        g = GROUPS.get(k) if k % STEP == 0 else None
        if g is not None:
            g = g[(g.liq_rank <= c["topn"])]
            j = g.j.values.astype(int)
            ok = np.isfinite(PX[k, j]) & np.isfinite(SIG[k, j]) & np.isfinite(BETA[k, j]) & np.isfinite(ISIG[k, j])
            j = j[ok][:NMAX]; n = len(j)
            w_tgt = np.zeros(N)
            if n >= 10:
                a = g[c["alpha"]].values[ok][:NMAX].astype(float)
                if pmap is not None:                       # permutation null: every name receives another name's signal path
                    src = dict(zip(g.j.values.astype(int), g[c["alpha"]].values.astype(float)))
                    a = np.array([src.get(int(pmap[x]), 0.0) for x in j])
                a = np.nan_to_num((a - a.mean()) / (a.std() + 1e-12))
                alpha = float(g.ic_use.iloc[0]) * ISIG[k, j] * np.sqrt(24) * a
                if c["carry"]: alpha = alpha - 24.0 * FUND[k - 1, j]      # expected 24h funding paid by a long (last known rate)
                Rw = np.nan_to_num(R1[k - 720:k][:, j])
                Cm = np.corrcoef(Rw, rowvar=False); Cm = np.nan_to_num(Cm, nan=0.0); np.fill_diagonal(Cm, 1.0)
                Cm = 0.7 * Cm + 0.3 * np.eye(n)            # linear shrinkage toward identity
                d = SIG[k, j] * np.sqrt(24)
                Lc = np.linalg.cholesky(Cm * np.outer(d, d) + 1e-12 * np.eye(n))
                pad = lambda v: np.concatenate([v, np.zeros(NMAX - n)])
                Lt = np.zeros((NMAX, NMAX)); Lt[:n, :n] = Lc.T
                scale = (1 - 0.5 * float(g.hmm2.iloc[0])) if c["regime"] else 1.0
                par["alpha"].value = pad(alpha) * 1e3
                par["w0"].value = pad(w[j]); par["kap"].value = pad(c["lam"] * cost_i[j]) * 1e3
                par["Lt"].value = Lt; par["ub"].value = pad(np.full(n, c["cap"]))
                par["beta"].value = pad(BETA[k, j]) if c["neutral"] else np.zeros(NMAX)
                par["neu"].value = 1.0 if c["neutral"] else 0.0
                par["s"].value = c["vol"] / np.sqrt(365) * scale
                try:
                    prob.solve(solver=cp.CLARABEL, warm_start=True)
                    sol = wv.value[:n] if wv.value is not None and prob.status in ("optimal", "optimal_inaccurate") else w[j]
                except Exception:
                    sol = w[j]
                sol = np.where(np.abs(sol) < 1e-5, 0.0, sol)
                w_tgt[j] = sol
            dw = w_tgt - w                                 # names that left the tradable set are closed here too
            turn = np.abs(dw).sum(); tc = (np.abs(dw) * cost_i).sum()
            if c["log_trades"] and k >= K1 - 90 * 24:
                nz = np.nonzero(dw)[0]; trades += [(k, int(x), dw[x]) for x in nz]
            w = w_tgt
        r = np.nan_to_num(RET[k])
        gross_r = float(w @ r); fund = float(-(w @ FUND[k]))
        net = gross_r + fund - tc
        rec[k - K0] = (net, gross_r, tc, fund, np.abs(w).sum(), w.sum(), turn, (w != 0).sum())
        w = w * (1 + r) / (1 + gross_r)
    df = pd.DataFrame(rec, columns=["net", "gross", "cost", "fund", "gross_exp", "net_exp", "turn", "npos"],
                      index=pd.to_datetime(grid[K0:K1], unit="s"))
    if c["log_trades"]:
        pd.DataFrame(trades, columns=["k", "j", "dw"]).to_parquet(OUT / "trades_last90.parquet")
    return df


def sharpe(x):
    d = (1 + x).resample("1D").prod() - 1
    return d.mean() / d.std() * np.sqrt(365)


def tag(cfg):
    return "_".join(f"{k}-{v}" for k, v in cfg.items() if k != "log_trades") or "base"


def job(cfg):
    t0 = time.time(); df = run(cfg); name = tag(cfg)
    df.to_parquet(OUT / f"{name}.parquet")
    return name, sharpe(df.net), sharpe(df.gross + df.fund), (1 + df.net).prod() - 1, df.turn.sum() / (len(df) / 24), time.time() - t0


if __name__ == "__main__":
    from multiprocessing import Pool
    what = sys.argv[1] if len(sys.argv) > 1 else "base"
    if what == "base":
        jobs = [dict(log_trades=True)]
    elif what == "grid":          # the full family of variants considered -> used for PBO / deflated Sharpe
        jobs = [dict(alpha=a, lam=l, topn=n) for a, l, n in itertools.product(("ens", "lgb", "tcn"), (1.0, 2.0, 4.0), (25, 40))
                if not (a == "ens" and l == 2.0 and n == 40)]
        jobs += [dict(regime=False), dict(vol=0.10), dict(vol=0.30)]
        jobs += [dict(carry=True, lam=l, topn=n) for l in (2.0, 4.0, 8.0) for n in (25, 40)] + [dict(lam=8.0), dict(lam=8.0, topn=25)]
    elif what == "ablate":        # "earn your increment": naive signals through the identical optimiser and costs
        jobs = [dict(alpha=a) for a in ("rev", "lowvol", "simple", "mom")] + \
               [dict(cmult=m) for m in (0.0, 0.5, 1.5, 2.0)] + [dict(neutral=False)]
    elif what == "rnn":           # online recurrent learner: full brain, each expert alone, cost/turnover variants
        jobs = [dict(log_trades=False), dict(carry=True, lam=4.0), dict(carry=True), dict(lam=4.0), dict(alpha="bilstm"), dict(alpha="gru"), dict(alpha="encdec")]
    elif what == "perm":
        jobs = [dict(perm=s, alpha="lgb", lam=4.0, topn=25) for s in range(int(sys.argv[2]) if len(sys.argv) > 2 else 20)]
    with Pool(3) as pool:
        for name, s_net, s_gross, tot, turn, sec in pool.imap_unordered(job, jobs):
            print(f"{name:42s} Sharpe net {s_net:6.2f} gross {s_gross:6.2f} total {tot:8.2%} turnover/day {turn:5.2f} ({sec:.0f}s)", flush=True)
