#!/usr/bin/env python3
"""Step 6 - trade-by-trade ONLINE learner on a chronological 60/30/10 train/test/validation split.

One "brain" walks forward through time exactly once (prequential / test-then-train):

    at every 4h decision instant k
      1. the trades decided at k-24h have just matured -> score them (who was right, who was wrong)
           a. update the trust in each expert head by multiplicative weights (Hedge) on its realised rank-IC
           b. update the running realised IC of the mixture (sets how much risk the portfolio may take)
           c. one gradient step on the matured cross-section, up-weighting the trades actually taken
              (top/bottom quintile) and the MISTAKES (wrong sign), then replay past trades from a
              mistake-prioritised experience buffer
      2. only then predict the cross-section at k with the freshly-updated weights and "take the trades"

The brain starts from random weights at the first train trade, and carries everything it has learned
from train into test, and from train+test into validation.  Nothing is ever fitted on a label that has
not fully realised, so every prediction in all three segments is out-of-sample in the online sense.

Hybrid recurrent architecture (three experts on a shared input):
    * bidirectional LSTM encoder over the 72h look-back window  (bidirectional only INSIDE the past window)
    * GRU encoder
    * encoder-decoder: both encoders initialise a GRU decoder that rolls out the next 6 x 4h residual-return path
"""
import time, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
H, STEP, L, NSTEP = 24, 4, 72, 6
SEED = 7
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(3)

A = np.load(ROOT / "data/arrays.npz")
grid, chan, PX, BETA, ELIG = A["grid"], A["chan"], A["PX"], A["beta"], A["elig"]
T, N = PX.shape
D = pd.read_parquet(ROOT / "data/features.parquet", columns=["k", "j", "liq_rank", "y_z", "y_res", "y_raw"])
D = D[D.k % STEP == 0].reset_index(drop=True)

# 4h-step residual-return path targets (cross-sectional z-scores) for the decoder
lpx = np.log(PX)
f4 = np.full((T, N), np.nan); f4[:-STEP] = lpx[STEP:] - lpx[:-STEP]
m4 = np.nanmean(np.where(ELIG, f4, np.nan), axis=1)
r4 = np.where(ELIG, f4 - np.nan_to_num(BETA) * m4[:, None], np.nan)
r4z = np.clip((r4 - np.nanmean(r4, 1, keepdims=True)) / (np.nanstd(r4, 1, keepdims=True) + 1e-12), -5, 5)


class HybridRNN(nn.Module):
    def __init__(self, cin=8, hl=24, hg=32, hd=32):
        super().__init__()
        self.bilstm = nn.LSTM(cin, hl, batch_first=True, bidirectional=True)
        self.gru = nn.GRU(cin, hg, batch_first=True)
        self.h_lstm = nn.Linear(4 * hl, 1)                 # expert 1: BiLSTM summary (mean-pool + final states)
        self.h_gru = nn.Linear(hg, 1)                      # expert 2: GRU final state
        self.bridge = nn.Linear(4 * hl + hg, hd)           # encoder -> decoder initial state
        self.dec = nn.GRUCell(1, hd)                       # expert 3: autoregressive GRU decoder
        self.d_out = nn.Linear(hd, 1)

    def forward(self, x):
        o, _ = self.bilstm(x)
        s_l = torch.cat([o.mean(1), o[:, -1, :o.shape[2] // 2], o[:, 0, o.shape[2] // 2:]], 1)
        _, hg = self.gru(x); s_g = hg[0]
        h = torch.tanh(self.bridge(torch.cat([s_l, s_g], 1)))
        y = torch.zeros(len(x), 1); path = []
        for _ in range(NSTEP):
            h = self.dec(y, h); y = self.d_out(h); path.append(y)
        path = torch.cat(path, 1)                          # predicted z of each future 4h step
        return self.h_lstm(s_l).squeeze(1), self.h_gru(s_g).squeeze(1), path.sum(1) / np.sqrt(NSTEP), path


def gmadl(pred, y, w, a=3.0):
    return -(w * (torch.sigmoid(a * pred * y) - 0.5) * y.abs()).sum() / w.sum()


def loss_fn(out, y, ypath, pmask, w):
    e1, e2, e3, path = out
    l = gmadl(e1, y, w) + gmadl(e2, y, w) + gmadl(e3, y, w)
    mse = (((path - ypath) ** 2) * pmask).sum() / pmask.sum().clamp(min=1)
    per = -((torch.sigmoid(3.0 * (e1 + e2 + e3) / 3 * y) - 0.5) * y.abs()).detach()       # per-sample loss -> replay priority
    return l + 0.25 * mse, per


def windows(k, j):
    return torch.from_numpy(chan[(k[:, None] + np.arange(-L, 0)[None, :]), j[:, None], :])


def path_targets(k, j):
    p = np.stack([r4z[np.minimum(k + STEP * s, T - 1), j] for s in range(NSTEP)], 1)
    return torch.from_numpy(np.nan_to_num(p).astype(np.float32)), torch.from_numpy(np.isfinite(p).astype(np.float32))


zs = lambda v: (v - v.mean()) / (v.std() + 1e-9)
rank_ic = lambda p, y: float(pd.Series(p).rank().corr(pd.Series(y).rank()))

groups = {k: g for k, g in D.groupby("k")}
ks = np.array(sorted(k for k, g in groups.items() if len(g) >= 20 and k > L + 1))
n = len(ks); b1, b2 = int(0.6 * n), int(0.9 * n)
seg_of = lambda i: "train" if i < b1 else ("test" if i < b2 else "validation")
print("decision instants", n, "| train", pd.to_datetime(grid[ks[[0, b1 - 1]]], unit="s").strftime("%Y-%m-%d").tolist(),
      "| test", pd.to_datetime(grid[ks[[b1, b2 - 1]]], unit="s").strftime("%Y-%m-%d").tolist(),
      "| validation", pd.to_datetime(grid[ks[[b2, n - 1]]], unit="s").strftime("%Y-%m-%d").tolist(), flush=True)

net = HybridRNN()
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
hedge = np.ones(3) / 3; ETA = 0.5                           # trust in [BiLSTM, GRU, encoder-decoder]
ic_run, ic_n, HL = 0.0, 0, 180.0                            # running realised IC of the mixture (half-life 30 days)
buf_k, buf_j, buf_y, buf_p = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32), np.empty(0, np.float32))
BUF_MAX = 60000
pending = {}                                                # k -> (j, expert scores, mixture) awaiting their outcome
rows, log = [], []
t0 = time.time()
for i, k in enumerate(ks):
    # ---------- 1. learn from the trades that have just matured ----------
    km = k - H
    if km in pending:
        j_m, ex_m, mix_m = pending.pop(km)
        y = groups[km].set_index("j").y_z.reindex(j_m).values.astype(np.float32)
        ok = np.isfinite(y)
        if ok.sum() >= 15:
            ics = np.array([rank_ic(e[ok], y[ok]) for e in ex_m])
            hedge = hedge * np.exp(ETA * np.nan_to_num(ics)); hedge = np.maximum(hedge / hedge.sum(), 0.05); hedge /= hedge.sum()
            icm = rank_ic(mix_m[ok], y[ok]); a = 1 - 0.5 ** (1 / HL)
            ic_run = ic_run + a * (icm - ic_run) if ic_n else icm; ic_n += 1
            jj, yy, mm = j_m[ok].astype(np.int64), y[ok], mix_m[ok]
            q = pd.Series(mm).rank(pct=True).values
            traded = (q >= 0.8) | (q <= 0.2)                                 # the trades the brain actually took
            mistake = np.sign(mm) != np.sign(yy)
            w = 1.0 + 1.0 * traded + 0.5 * (traded & mistake)                # mistakes on live trades weigh most
            kk = np.full(len(jj), km, np.int64)
            net.train()
            yp, pm = path_targets(kk, jj)
            loss, per = loss_fn(net(windows(kk, jj)), torch.from_numpy(yy), yp, pm, torch.from_numpy(w.astype(np.float32)))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            buf_k, buf_j, buf_y = np.concatenate([buf_k, kk]), np.concatenate([buf_j, jj]), np.concatenate([buf_y, yy])
            buf_p = np.concatenate([buf_p, per.numpy() - per.min().item() + 0.05])
            if len(buf_k) > BUF_MAX:
                buf_k, buf_j, buf_y, buf_p = buf_k[-BUF_MAX:], buf_j[-BUF_MAX:], buf_y[-BUF_MAX:], buf_p[-BUF_MAX:]
            for _ in range(2):                                               # replay: revisit past trades, worst first
                if len(buf_k) < 512: break
                s = np.random.choice(len(buf_k), 256, replace=False, p=buf_p / buf_p.sum())
                yp, pm = path_targets(buf_k[s], buf_j[s])
                loss, per = loss_fn(net(windows(buf_k[s], buf_j[s])), torch.from_numpy(buf_y[s]), yp, pm, torch.ones(256))
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                buf_p[s] = per.numpy() - per.min().item() + 0.05
            log.append((k, seg_of(i), icm, *ics, *hedge, ic_run))
    # ---------- 2. decide the trades at k with what has been learned so far ----------
    g = groups[k]; j = g.j.values.astype(np.int64)
    net.eval()
    with torch.no_grad():
        e1, e2, e3, _ = net(windows(np.full(len(j), k, np.int64), j))
    ex = [zs(e.numpy()) for e in (e1, e2, e3)]
    mix = zs(hedge[0] * ex[0] + hedge[1] * ex[1] + hedge[2] * ex[2])
    pending[k] = (j, ex, mix)
    ic_use = float(np.clip(0.5 * ic_run, 0, 0.05)) if ic_n >= 60 else 0.0   # no risk until 10 days of scored trades
    rows.append(pd.DataFrame({"k": k, "j": j.astype(np.int16), "liq_rank": g.liq_rank.values, "p_rnn": mix.astype(np.float32),
                              "p_bilstm": ex[0], "p_gru": ex[1], "p_encdec": ex[2], "ic": ic_use, "seg": seg_of(i),
                              "y_z": g.y_z.values, "y_res": g.y_res.values}))
    if i % 400 == 0:
        print(f"{i:5d}/{n} {seg_of(i):10s} {pd.to_datetime(grid[k], unit='s'):%Y-%m-%d} runIC {ic_run:+.4f} "
              f"trust lstm/gru/encdec {np.round(hedge, 2).tolist()} {time.time() - t0:.0f}s", flush=True)
P = pd.concat(rows, ignore_index=True); P.to_parquet(ROOT / "data/preds_rnn.parquet")
Lg = pd.DataFrame(log, columns=["k", "seg", "ic_mix", "ic_bilstm", "ic_gru", "ic_encdec", "w_bilstm", "w_gru", "w_encdec", "ic_run"])
Lg.to_parquet(ROOT / "data/rnn_log.parquet")
print(Lg.groupby("seg")[["ic_mix", "ic_bilstm", "ic_gru", "ic_encdec"]].agg(["mean"]).round(4).to_string())
print("final trust", np.round(hedge, 3).tolist(), "done", f"{time.time() - t0:.0f}s")
