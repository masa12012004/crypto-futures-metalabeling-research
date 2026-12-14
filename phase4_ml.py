#!/usr/bin/env python3
"""
PHASE 4 - Walk-forward ML / DL meta-labelling
=============================================

    python phase4_ml.py                         # full walk-forward simulation (backtest)
    python phase4_ml.py --mode fast             # live job: retrain fast models now (every 4h)
    python phase4_ml.py --mode full             # live job: retrain full stack now (daily)
    python phase4_ml.py --tune-every-days 7     # cheaper simulation: Optuna weekly

Input : phase1 features, phase2 regimes, phase3 events (filled trades + labels)
Output -> phase4_models/
    oof_predictions.parquet   per event: P(win) from every model + the ensemble,
                              each produced ONLY by a model trained before the event
    retrain_log.csv           every retrain: sizes, validation AUC / logloss, weights
    metrics.json              out-of-sample AUC / Brier / logloss per model
    calibration.csv           reliability table (predicted vs realised win rate)
    lift_by_decile.csv        realised NET return by predicted-probability decile
    feature_importance.csv    LightGBM gain importance (last full model)
    production/fast/, production/full/   the models phase 6 trades with

What the ML is for (meta-labelling, Lopez de Prado ch. 3)
---------------------------------------------------------
The primary strategies in phase 3 decide the SIDE. The models here decide
WHETHER to take the trade: they estimate P(net P&L > 0 | features, strategy,
regime). The trade is taken only if expected value after costs is positive
(phase 5). This is how "fewer losing trades" is pursued without letting the
model invent directions of its own.

Model families
--------------
  lgbm      LightGBM, Optuna-tuned on the daily run, reused by the 4h run
  xgb       XGBoost, same schedule
  lstm      LSTM over the last 60 bars (8 channels)
  gru       GRU over the same sequence
  lstm_gru  stacked LSTM -> GRU
  hybrid    GRU sequence encoder + MLP on the ~80 tabular features ("LSTM-ANN")
            the 4h run fine-tunes the latest daily hybrid (warm start, minutes on CPU)

Validation discipline
---------------------
* Purging: a trade enters a training set only once its label is KNOWN, i.e.
  exit_time <= retrain_time - embargo. Triple-barrier labels overlap in time;
  without purging, training labels would contain information from after the
  prediction time.
* Inner CV for Optuna is expanding-window by time, purged the same way.
* Probabilities are calibrated (isotonic, or Platt on small samples) on the
  most recent purged slice of the training window.
* Ensemble weights are proportional to (validation AUC - 0.5). A family with no
  skill on validation gets zero weight; if nothing has skill the ensemble
  returns the base rate and phase 5 takes no trades.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config as C
from common import get_logger, save_json, save_parquet, timed

warnings.filterwarnings("ignore")
OUT = C.P4_DIR
PROD = OUT / "production"
log = get_logger("phase4", OUT / "phase4.log")

FEAT_LIST = json.loads((C.P1_DIR / "feature_list.json").read_text()) if (C.P1_DIR / "feature_list.json").exists() else None

DIRECTIONAL = ["r1", "r3", "r5", "r15", "r30", "r60", "r240", "ret_24h", "skew60", "skew240",
               "rs_asym60", "rs_asym240", "vwap_z60", "vwap_z240", "vwap_day_z", "bb_z20", "bb_z60",
               "dist_24h_high", "dist_24h_low", "trend_t30", "trend_t120", "resid15", "resid60",
               "ou_z", "btc_r15", "btc_r60", "btc_trend_t120"]
CENTERED_DIRECTIONAL = ["range_pos60", "range_pos1440", "xs_rank_ret_24h", "xs_rank_r60",
                        "xs_rank_r15", "xs_rank_skew60", "mkt_breadth60"]
SEQ_DIRECTIONAL = {"r1", "vwap_z60", "bb_z20", "range_pos60", "resid15", "btc_r15"}
REGIME_COLS = ["trend_regime", "vol_regime", "vol_pct", "hmm_state", "hmm_p0", "hmm_p1", "hmm_p2",
               "cp_prob", "run_length", "mkt_bias"]
EVENT_COLS = ["side", "strategy_code", "tp_bp", "sl_bp", "slip_bp", "cost_sigma", "tp_sl_ratio"]
STRATS = list(C.STRATEGY_BARRIERS)
GBM_FAMILIES = ["lgbm", "xgb"]
DL_FAMILIES = ["lstm", "gru", "lstm_gru", "hybrid"]


# =========================================================== dataset
def model_columns() -> List[str]:
    return FEAT_LIST["model_features"] + REGIME_COLS + EVENT_COLS


def transform_inputs(tab: pd.DataFrame, S: np.ndarray, side, strategy, tp_bp, sl_bp, slip_bp,
                     sigma15) -> Tuple[pd.DataFrame, np.ndarray]:
    """Raw features + regimes + event facts -> exact model inputs.

    The ONE function used by both training (phase 4) and live scoring
    (phase 6), so the model can never see differently-built inputs in
    production than it saw in training.
    """
    tab = tab.copy()
    S = S.copy()
    sf = FEAT_LIST["seq_features"]
    side = np.asarray(side, dtype=np.float32)
    # Express every directional quantity "in the direction of the trade", so one
    # model can serve longs and shorts: +r15 means the move already went our way.
    for c in DIRECTIONAL:
        tab[c] = tab[c].values * side
    for c in CENTERED_DIRECTIONAL:
        tab[c] = (tab[c].values - 0.5) * side
    for j, c in enumerate(sf):
        if c in SEQ_DIRECTIONAL:
            S[:, :, j] = (S[:, :, j] - (0.5 if c == "range_pos60" else 0.0)) * side[:, None]
    tab["side"] = side
    tab["strategy_code"] = pd.Series(np.asarray(strategy)).map({s: i for i, s in enumerate(STRATS)}).values
    tab["tp_bp"] = np.asarray(tp_bp, dtype=np.float64)
    tab["sl_bp"] = np.asarray(sl_bp, dtype=np.float64)
    tab["slip_bp"] = np.asarray(slip_bp, dtype=np.float64)
    rt_fee_bp = 1e4 * (C.COSTS.fee_rate(True) + C.COSTS.fee_rate(False))
    tab["cost_sigma"] = (rt_fee_bp + np.asarray(slip_bp)) / (1e4 * np.asarray(sigma15, dtype=np.float64) + 1e-9)
    tab["tp_sl_ratio"] = np.asarray(tp_bp) / (np.asarray(sl_bp) + 1e-9)
    return tab[model_columns()].astype(np.float32), S


def build_dataset() -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Tabular frame (one row per filled event) + sequence tensor [n, L, F]."""
    ev = pd.read_parquet(C.P3_DIR / "events.parquet")
    ev = ev[ev.filled].copy().sort_values("time").reset_index(drop=True)
    mf = FEAT_LIST["model_features"]
    sf = FEAT_LIST["seq_features"]
    L = C.WF.seq_len
    tab_parts, seqs, order = [], [], []
    for sym, g in ev.groupby("symbol"):
        f = pd.read_parquet(C.P1_DIR / "features" / f"{sym}.parquet", columns=sorted(set(mf + sf)))
        r = pd.read_parquet(C.P2_DIR / "regimes" / f"{sym}.parquet", columns=REGIME_COLS).reindex(f.index)
        pos = g["pos"].values
        X = f[mf].iloc[pos].reset_index(drop=True)
        R = r.iloc[pos].reset_index(drop=True)
        part = pd.concat([X, R], axis=1)
        part.index = g.index
        tab_parts.append(part)
        M = np.nan_to_num(f[sf].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        W = np.lib.stride_tricks.sliding_window_view(M, L, axis=0)      # [N-L+1, F, L]
        seqs.append(np.transpose(W[pos - L + 1], (0, 2, 1)).astype(np.float32))
        order.append(g.index.values)
    tab = pd.concat(tab_parts).sort_index()
    idx = np.concatenate(order)
    S = np.empty((len(ev), L, len(sf)), dtype=np.float32)
    S[idx] = np.concatenate(seqs)

    tab, S = transform_inputs(tab, S, ev["side"].values, ev["strategy"].astype(str).values,
                              ev["tp_bp"].values, ev["sl_bp"].values, ev["slip_bp"].values,
                              ev["sigma15"].values)
    cols = model_columns()

    # "side" is deliberately NOT in meta: it is already a model column (float),
    # and a duplicate column name breaks parquet output.
    meta = ev[["event_id", "symbol", "strategy", "time", "entry_time", "exit_time",
               "net_ret", "gross_ret", "hold_min", "exit_type", "w_unique"]].copy()
    meta["y"] = (ev["net_ret"].values > 0).astype(np.int8)
    df = pd.concat([meta.reset_index(drop=True), tab.reset_index(drop=True)], axis=1)
    return df, S, cols


# =========================================================== scaling
class RobustScaler:
    def fit(self, X: np.ndarray):
        flat = X.reshape(-1, X.shape[-1])
        self.med = np.nanmedian(flat, axis=0)
        q75, q25 = np.nanpercentile(flat, [75, 25], axis=0)
        self.iqr = np.where((q75 - q25) > 1e-9, q75 - q25, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.med) / self.iqr
        return np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -5, 5).astype(np.float32)


# =========================================================== calibration
class Calibrator:
    """Isotonic when there are enough validation points, Platt scaling otherwise."""

    def fit(self, p: np.ndarray, y: np.ndarray):
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        self.kind = "identity"
        if len(np.unique(y)) < 2 or len(y) < 100:
            return self
        if len(y) >= 1500:
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(p, y)
            self.kind = "isotonic"
        else:
            lg = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
            self.m = LogisticRegression(C=1.0).fit(lg[:, None], y)
            self.kind = "platt"
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        if self.kind == "isotonic":
            return self.m.predict(p)
        if self.kind == "platt":
            lg = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
            return self.m.predict_proba(lg[:, None])[:, 1]
        return p


# =========================================================== GBMs
DEFAULT_PARAMS = {
    "lgbm": dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=80,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0),
    "xgb": dict(n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=20,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0),
}


def make_gbm(family: str, params: dict):
    if family == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(objective="binary", n_jobs=2, verbose=-1,
                              random_state=C.WF.random_seed, **params)
    from xgboost import XGBClassifier
    return XGBClassifier(objective="binary:logistic", n_jobs=2, tree_method="hist",
                         eval_metric="logloss", random_state=C.WF.random_seed, **params)


def purged_folds(t_sig: np.ndarray, t_exit: np.ndarray, k: int, embargo_ns: int):
    """Expanding-window folds by time; training rows whose label ends after
    (test start - embargo) are purged."""
    edges = np.quantile(t_sig, np.linspace(0, 1, k + 1))
    for i in range(1, k):
        lo, hi = edges[i], edges[i + 1]
        te = (t_sig >= lo) & (t_sig <= hi)
        tr = t_exit < lo - embargo_ns
        if tr.sum() > 200 and te.sum() > 100:
            yield np.flatnonzero(tr), np.flatnonzero(te)


def tune_gbm(family: str, X, y, w, t_sig, t_exit, n_trials: int) -> dict:
    import optuna
    from sklearn.metrics import log_loss
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    emb = C.WF.embargo_minutes * 60 * 10**9
    folds = list(purged_folds(t_sig, t_exit, 4, emb))
    if not folds or n_trials <= 0:
        return DEFAULT_PARAMS[family]

    def objective(trial):
        if family == "lgbm":
            p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
                     learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                     num_leaves=trial.suggest_int("num_leaves", 7, 63),
                     min_child_samples=trial.suggest_int("min_child_samples", 20, 300, log=True),
                     subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                     colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                     reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True))
        else:
            p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
                     learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                     max_depth=trial.suggest_int("max_depth", 2, 7),
                     min_child_weight=trial.suggest_float("min_child_weight", 1, 100, log=True),
                     subsample=trial.suggest_float("subsample", 0.5, 1.0),
                     colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                     reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True))
        losses = []
        for tr, te in folds:
            m = make_gbm(family, p).fit(X[tr], y[tr], sample_weight=w[tr])
            losses.append(log_loss(y[te], m.predict_proba(X[te])[:, 1], labels=[0, 1]))
        return float(np.mean(losses))

    st = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=C.WF.random_seed))
    st.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(st.best_params)
    if family == "lgbm":
        best["subsample_freq"] = 1
    return best


# =========================================================== deep learning
try:
    import torch
    from torch import nn
    torch.set_num_threads(max(1, min(4, __import__("os").cpu_count() or 1)))
except ImportError:                     # GBM-only installs still work
    torch, nn = None, None


def _torch():
    if torch is None:
        raise ImportError("PyTorch not installed; run with --families lgbm,xgb")
    return torch


class SeqNet(nn.Module if nn is not None else object):
    """lstm | gru | lstm_gru | hybrid (GRU encoder + tabular MLP)."""

    def __init__(self, kind: str, n_seq: int, n_tab: int, hidden: int = 32):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.rnn = nn.LSTM(n_seq, hidden, batch_first=True)
        elif kind == "gru":
            self.rnn = nn.GRU(n_seq, hidden, batch_first=True)
        elif kind == "lstm_gru":
            self.rnn = nn.LSTM(n_seq, hidden, batch_first=True)
            self.rnn2 = nn.GRU(hidden, hidden, batch_first=True)
        elif kind == "hybrid":
            self.rnn = nn.GRU(n_seq, hidden, batch_first=True)
            self.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.GELU(), nn.Dropout(0.2),
                                     nn.Linear(64, 32), nn.GELU())
        else:
            raise ValueError(kind)
        head_in = hidden + (32 if kind == "hybrid" else 0)
        self.norm = nn.LayerNorm(head_in)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(head_in, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, s, x):
        o, _ = self.rnn(s)
        if self.kind == "lstm_gru":
            o, _ = self.rnn2(o)
        z = o[:, -1, :]
        if self.kind == "hybrid":
            z = torch.cat([z, self.tab(x)], dim=1)
        return self.head(self.norm(z)).squeeze(-1)


def build_net(kind: str, n_seq: int, n_tab: int, hidden: int = 32):
    _torch()
    return SeqNet(kind, n_seq, n_tab, hidden)


def train_net(net, S, X, y, w, S_val, X_val, y_val, epochs: int, lr: float = 1e-3,
              batch: int = C.WF.dl_batch, seed: int = C.WF.random_seed):
    """AdamW + cosine schedule, grad-clip 1.0, early stopping on validation loss."""
    torch = _torch()
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, epochs * int(np.ceil(len(y) / batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
    St, Xt = torch.from_numpy(S), torch.from_numpy(X)
    yt, wt = torch.from_numpy(y.astype(np.float32)), torch.from_numpy((w / w.mean()).astype(np.float32))
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = (lossf(net(St[b], Xt[b]), yt[b]) * wt[b]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        if S_val is not None and len(y_val) > 50:
            vl = float(lossf(predict_net(net, S_val, X_val, raw=True), torch.from_numpy(y_val.astype(np.float32))).mean())
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 2:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net


def predict_net(net, S, X, raw: bool = False):
    torch = _torch()
    net.eval()
    with torch.no_grad():
        out = []
        for i in range(0, len(S), 4096):
            out.append(net(torch.from_numpy(S[i:i + 4096]), torch.from_numpy(X[i:i + 4096])))
        z = torch.cat(out) if out else torch.zeros(0)
    return z if raw else torch.sigmoid(z).numpy()


# =========================================================== model bundles
class Bundle:
    """Everything needed to score new events: scalers, models, calibrators, weights."""

    def __init__(self, kind: str):
        self.kind = kind            # "fast" or "full"
        self.models: Dict[str, object] = {}
        self.calib: Dict[str, Calibrator] = {}
        self.val_auc: Dict[str, float] = {}
        self.val_ll: Dict[str, float] = {}
        self.weights: Dict[str, float] = {}
        self.params: Dict[str, dict] = {}
        self.tab_scaler: Optional[RobustScaler] = None
        self.seq_scaler: Optional[RobustScaler] = None
        self.base_rate = 0.5
        self.trained_at = None
        self.n_train = 0

    def predict(self, X: np.ndarray, S: np.ndarray) -> Dict[str, np.ndarray]:
        out = {}
        Xs = self.tab_scaler.transform(X) if self.tab_scaler else None
        Ss = self.seq_scaler.transform(S) if self.seq_scaler else None
        for fam, m in self.models.items():
            p = m.predict_proba(X)[:, 1] if fam in GBM_FAMILIES else predict_net(m, Ss, Xs)
            out[fam] = self.calib[fam](p)
        return out


def ensemble(preds: Dict[str, np.ndarray], weights: Dict[str, float], base_rate: float, n: int) -> np.ndarray:
    tot = sum(weights.get(k, 0.0) for k in preds)
    if tot <= 0:
        return np.full(n, base_rate)
    return sum(weights.get(k, 0.0) * p for k, p in preds.items()) / tot


def fit_bundle(kind: str, X, S, y, w, t_sig, t_exit, families: List[str], params: Dict[str, dict],
               epochs: int, warm: Optional["Bundle"] = None, tune_trials: int = 0) -> Bundle:
    from sklearn.metrics import log_loss, roc_auc_score
    b = Bundle(kind)
    b.base_rate = float(np.average(y, weights=w))
    b.n_train = len(y)
    # Most recent 15% (by signal time) = validation for calibration, weights,
    # early stopping. Purged: training rows must have exited before it starts.
    cut = np.quantile(t_sig, 0.85)
    emb = C.WF.embargo_minutes * 60 * 10**9
    va = t_sig >= cut
    tr = t_exit < cut - emb
    if tr.sum() < 300 or va.sum() < 100:
        return b
    if warm is not None and warm.tab_scaler is not None and any(f in DL_FAMILIES for f in families):
        # fine-tuned nets must see inputs on the scale they were trained on
        b.tab_scaler, b.seq_scaler = warm.tab_scaler, warm.seq_scaler
    else:
        b.tab_scaler = RobustScaler().fit(X[tr])
        b.seq_scaler = RobustScaler().fit(S[tr])
    Xs_tr, Xs_va = b.tab_scaler.transform(X[tr]), b.tab_scaler.transform(X[va])
    Ss_tr, Ss_va = b.seq_scaler.transform(S[tr]), b.seq_scaler.transform(S[va])

    for fam in families:
        t0 = time.time()
        try:
            if fam in GBM_FAMILIES:
                p = params.get(fam) or DEFAULT_PARAMS[fam]
                if tune_trials > 0:
                    p = tune_gbm(fam, X[tr], y[tr], w[tr], t_sig[tr], t_exit[tr], tune_trials)
                b.params[fam] = p
                m = make_gbm(fam, p).fit(X[tr], y[tr], sample_weight=w[tr])
                pv = m.predict_proba(X[va])[:, 1]
                # refit on everything known (train + validation) for deployment
                m_all = make_gbm(fam, p).fit(X[tr | va], y[tr | va], sample_weight=w[tr | va])
                b.models[fam] = m_all
            else:
                if warm is not None and fam in warm.models and warm.seq_scaler is not None:
                    import copy
                    net = copy.deepcopy(warm.models[fam])
                    lr = 3e-4
                else:
                    net = build_net(fam, S.shape[2], X.shape[1])
                    lr = 1e-3
                net = train_net(net, Ss_tr, Xs_tr, y[tr], w[tr], Ss_va, Xs_va, y[va], epochs, lr=lr)
                pv = predict_net(net, Ss_va, Xs_va)
                b.models[fam] = net
            cal = Calibrator().fit(pv, y[va])
            pc = cal(pv)
            b.calib[fam] = cal
            b.val_auc[fam] = float(roc_auc_score(y[va], pc)) if len(np.unique(y[va])) > 1 else 0.5
            b.val_ll[fam] = float(log_loss(y[va], np.clip(pc, 1e-4, 1 - 1e-4), labels=[0, 1]))
            b.weights[fam] = max(0.0, b.val_auc[fam] - 0.5)
            log.debug("%s/%s trained in %.1fs auc=%.3f", kind, fam, time.time() - t0, b.val_auc[fam])
        except Exception as exc:                                          # noqa: BLE001
            log.warning("%s/%s failed: %s", kind, fam, exc)
    # DL models were fit on the train split only; their calibrators map them.
    # GBMs were refit on train+val; their calibrators are slightly conservative.
    return b


# =========================================================== walk-forward
def walk_forward(df: pd.DataFrame, S: np.ndarray, cols: List[str], families: List[str],
                 tune_every_days: int, fast_dl: bool, max_days: Optional[float] = None
                 ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = df[cols].to_numpy(np.float32)
    y = df["y"].to_numpy(np.int8)
    w = df["w_unique"].fillna(1.0).clip(0.05, 1.0).to_numpy(np.float64)
    t_sig = df["time"].values.astype("datetime64[ns]").astype(np.int64)
    t_exit = df["exit_time"].values.astype("datetime64[ns]").astype(np.int64)
    ns_h = 3600 * 10**9
    emb = C.WF.embargo_minutes * 60 * 10**9

    start = pd.Timestamp(df["time"].min()).floor("D") + pd.Timedelta(days=C.WF.burn_in_days)
    end = pd.Timestamp(df["time"].max())
    if max_days is not None:
        end = min(end, start + pd.Timedelta(days=max_days))
    fast_times = pd.date_range(start, end, freq=f"{C.WF.fast_retrain_hours}h")
    full_every = C.WF.full_retrain_hours // C.WF.fast_retrain_hours

    gbm_fams = [f for f in families if f in GBM_FAMILIES]
    dl_fams = [f for f in families if f in DL_FAMILIES]
    fast_fams = gbm_fams + (["hybrid"] if (fast_dl and "hybrid" in dl_fams) else [])

    preds = {f"p_fast_{f}": np.full(len(df), np.nan) for f in fast_fams}
    preds.update({f"p_full_{f}": np.full(len(df), np.nan) for f in families})
    preds["p_ens"] = np.full(len(df), np.nan)
    rlog = []
    full_b: Optional[Bundle] = None
    tuned: Dict[str, dict] = {}
    last_tune = None

    for i, T in enumerate(fast_times):
        Tn = int(T.value)
        known = t_exit <= Tn - emb
        # ---------------- daily full retrain
        if i % full_every == 0:
            do_tune = last_tune is None or (T - last_tune) >= pd.Timedelta(days=tune_every_days)
            trials = C.WF.optuna_trials_full if do_tune else 0
            t0 = time.time()
            full_b = fit_bundle("full", X[known], S[known], y[known], w[known], t_sig[known], t_exit[known],
                                families, tuned, C.WF.dl_epochs_full, warm=None, tune_trials=trials)
            if do_tune and full_b.params:
                tuned = {k: v for k, v in full_b.params.items()}
                last_tune = T
            rlog.append(dict(time=T, kind="full", n_train=int(known.sum()), secs=round(time.time() - t0, 1),
                             tuned=bool(do_tune), **{f"auc_{k}": v for k, v in full_b.val_auc.items()},
                             **{f"w_{k}": v for k, v in full_b.weights.items()}))
            log.info("[%s] FULL retrain n=%d in %.0fs | val AUC %s", T, known.sum(), time.time() - t0,
                     {k: round(v, 3) for k, v in full_b.val_auc.items()})
        # ---------------- 4h fast retrain on trailing window
        win = known & (t_sig >= Tn - C.WF.fast_window_days * 24 * ns_h)
        t0 = time.time()
        fast_b = fit_bundle("fast", X[win], S[win], y[win], w[win], t_sig[win], t_exit[win],
                            fast_fams, tuned, C.WF.dl_epochs_fast, warm=full_b, tune_trials=0)
        rlog.append(dict(time=T, kind="fast", n_train=int(win.sum()), secs=round(time.time() - t0, 1),
                         **{f"auc_{k}": v for k, v in fast_b.val_auc.items()},
                         **{f"w_{k}": v for k, v in fast_b.weights.items()}))

        # ---------------- predict the next 4h of signals
        Tend = Tn + C.WF.fast_retrain_hours * ns_h
        te = np.flatnonzero((t_sig >= Tn) & (t_sig < Tend))
        if len(te) == 0:
            continue
        comb_p, comb_w = {}, {}
        for tag, bnd in (("fast", fast_b), ("full", full_b)):
            if bnd is None or not bnd.models:
                continue
            pr = bnd.predict(X[te], S[te])
            for fam, p in pr.items():
                preds[f"p_{tag}_{fam}"][te] = p
                comb_p[f"{tag}_{fam}"] = p
                comb_w[f"{tag}_{fam}"] = bnd.weights.get(fam, 0.0)
        base = full_b.base_rate if full_b is not None else float(y[known].mean())
        preds["p_ens"][te] = ensemble(comb_p, comb_w, base, len(te))

    out = df[["event_id", "symbol", "strategy", "side", "time", "entry_time", "exit_time",
              "net_ret", "gross_ret", "hold_min", "exit_type", "y"]].copy()
    for k, v in preds.items():
        out[k] = v.astype(np.float32)
    return out, pd.DataFrame(rlog)


# =========================================================== reporting
def evaluate(oof: pd.DataFrame) -> dict:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    res = {}
    pcols = [c for c in oof.columns if c.startswith("p_")]
    for c in pcols:
        m = oof[c].notna()
        if m.sum() < 200 or oof.loc[m, "y"].nunique() < 2:
            continue
        p, y = oof.loc[m, c].clip(1e-4, 1 - 1e-4), oof.loc[m, "y"]
        res[c] = dict(n=int(m.sum()), auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                      logloss=float(log_loss(y, p)), base_rate=float(y.mean()),
                      brier_climatology=float(brier_score_loss(y, np.full(len(y), y.mean()))))
    return res


def calibration_table(oof: pd.DataFrame, col: str = "p_ens", bins: int = 10) -> pd.DataFrame:
    m = oof[col].notna()
    d = oof[m].copy()
    d["bin"] = pd.qcut(d[col], bins, labels=False, duplicates="drop")
    return d.groupby("bin").agg(n=("y", "size"), p_mean=(col, "mean"), win_rate=("y", "mean"),
                                net_bp=("net_ret", lambda x: 1e4 * x.mean()),
                                hold_med=("hold_min", "median")).reset_index()


# =========================================================== production
def train_production(kind: str, df, S, cols, families, fast_dl: bool) -> Path:
    """Train on everything known now and write to production/<kind>/."""
    X = df[cols].to_numpy(np.float32)
    y = df["y"].to_numpy(np.int8)
    w = df["w_unique"].fillna(1.0).clip(0.05, 1.0).to_numpy(np.float64)
    t_sig = df["time"].values.astype("datetime64[ns]").astype(np.int64)
    t_exit = df["exit_time"].values.astype("datetime64[ns]").astype(np.int64)
    now = t_exit.max()
    known = t_exit <= now
    prev_full = load_bundle("full")
    tuned = prev_full.params if prev_full is not None else {}
    if kind == "full":
        b = fit_bundle("full", X, S, y, w, t_sig, t_exit, families, {}, C.WF.dl_epochs_full,
                       tune_trials=C.WF.optuna_trials_full)
    else:
        win = known & (t_sig >= now - C.WF.fast_window_days * 24 * 3600 * 10**9)
        fams = [f for f in families if f in GBM_FAMILIES] + (["hybrid"] if fast_dl else [])
        b = fit_bundle("fast", X[win], S[win], y[win], w[win], t_sig[win], t_exit[win], fams, tuned,
                       C.WF.dl_epochs_fast, warm=prev_full)
    b.trained_at = pd.Timestamp.utcnow().isoformat()
    b.cols = cols
    d = PROD / kind
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "bundle.pkl.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(b, fh)
    tmp.replace(d / "bundle.pkl")              # atomic swap: the live trader never reads half a model
    save_json(dict(kind=kind, trained_at=b.trained_at, n_train=b.n_train, val_auc=b.val_auc,
                   weights=b.weights, params=b.params, base_rate=b.base_rate), d / "meta.json")
    log.info("production %s bundle saved: n=%d val AUC %s", kind, b.n_train,
             {k: round(v, 3) for k, v in b.val_auc.items()})
    return d / "bundle.pkl"


def load_bundle(kind: str) -> Optional[Bundle]:
    p = PROD / kind / "bundle.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


# =========================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4: ML/DL meta-labelling")
    ap.add_argument("--mode", choices=("walkforward", "fast", "full"), default="walkforward")
    ap.add_argument("--families", default="lgbm,xgb,lstm,gru,lstm_gru,hybrid")
    ap.add_argument("--tune-every-days", type=int, default=1)
    ap.add_argument("--no-fast-dl", action="store_true", help="4h job: GBMs only")
    ap.add_argument("--no-production", action="store_true")
    ap.add_argument("--max-days", type=float, default=None, help="smoke test: stop the walk-forward early")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    np.random.seed(C.WF.random_seed)

    with timed(log, "dataset build"):
        df, S, cols = build_dataset()
    log.info("dataset: %d filled events, %d tabular features, sequence %s, base win rate %.3f",
             len(df), len(cols), S.shape, df["y"].mean())

    if args.mode in ("fast", "full"):
        train_production(args.mode, df, S, cols, fams, fast_dl=not args.no_fast_dl)
        return 0

    with timed(log, "walk-forward"):
        oof, rlog = walk_forward(df, S, cols, fams, args.tune_every_days, fast_dl=not args.no_fast_dl,
                                 max_days=args.max_days)
    save_parquet(oof, OUT / "oof_predictions.parquet")
    rlog.to_csv(OUT / "retrain_log.csv", index=False)
    met = evaluate(oof)
    save_json(met, OUT / "metrics.json")
    cal = calibration_table(oof)
    cal.to_csv(OUT / "calibration.csv", index=False)
    cal.to_csv(OUT / "lift_by_decile.csv", index=False)

    # feature importance from the final full LightGBM
    if not args.no_production:
        p = train_production("full", df, S, cols, fams, fast_dl=not args.no_fast_dl)
        train_production("fast", df, S, cols, fams, fast_dl=not args.no_fast_dl)
        b = load_bundle("full")
        if b is not None and "lgbm" in b.models:
            imp = pd.DataFrame(dict(feature=cols, gain=b.models["lgbm"].booster_.feature_importance("gain")))
            imp.sort_values("gain", ascending=False).to_csv(OUT / "feature_importance.csv", index=False)

    pd.set_option("display.width", 200)
    if met:
        log.info("OUT-OF-SAMPLE model quality:\n%s",
                 pd.DataFrame(met).T[["n", "auc", "brier", "brier_climatology", "logloss"]].round(4).to_string())
    else:
        log.info("too few out-of-sample events for metrics (smoke test?)")
    log.info("Ensemble reliability / lift (predicted P(win) decile -> realised):\n%s",
             cal.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    # Re-import so pickled classes are phase4_ml.Bundle, not __main__.Bundle;
    # otherwise phase 6 could not unpickle the production models.
    import phase4_ml
    sys.exit(phase4_ml.main())
