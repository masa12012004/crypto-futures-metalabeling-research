# Crypto Perpetual Futures — Meta-Labelling, Cost Attribution and Two Honest Failures

Two independent systematic research programmes on **Delta Exchange India crypto
perpetual futures**, built to the López de Prado protocol — triple-barrier labels,
meta-labelling, purged walk-forward, probability calibration, deflated Sharpe,
PBO and permutation nulls — and both concluding **do not deploy**.

That conclusion *is* the deliverable. This repository exists to document how a
model can be genuinely predictive and still lose money, and to show the
measurements that prove it.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Verdict](https://img.shields.io/badge/verdict-FAIL%20·%20do%20not%20deploy-critical.svg)](#study-1--minute-level-meta-labelling-6-phase-pipeline)
[![Validation](https://img.shields.io/badge/validation-purged%20WF%20·%20DSR%20·%20PBO-informational.svg)](#validation)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The headline finding

> **Both studies produced models with real, measurable predictive skill — and both
> lost money anyway. The edge was never the binding constraint; the cost floor and
> the gap between ranking and expected return were.**

| | Study 1 — minute-level | Study 2 — hourly cross-section |
|---|---|---|
| Universe | 9 Delta perps, 90 days, 1-minute | 276 perps (**26 delisted included**), 2.4 years, hourly |
| Model | Meta-labelling: LightGBM / XGBoost / LSTM / GRU / hybrid | LightGBM + multi-scale Inception-TCN, online BiLSTM→GRU learner |
| **Skill measured** | ensemble **AUC 0.599**, Brier 0.2374 vs 0.2444 climatology — **calibrated** | **rank-IC 0.048 (t ≈ 8)**, positive in **22 of 23** test months |
| Net result | **−19.4 bp/trade**; ₹10,000 → ₹40 unfiltered | **−17.3%** over 22 months |
| Why it failed | Gross ex-slippage **−0.5 bp** — no directional edge; the entire loss is the 7–12 bp fee floor | Forecast is real, but spread earns 22 bp/day against 630 bp/day of vol |
| Verdict | **FAIL** — `phase6_live.py` refuses to start | **FAIL** — no variant positive in all three segments |

### The two mechanisms, stated precisely

**1. A calibrated model that learned the wrong thing.** In Study 1 the meta-model
is well calibrated and has real lift — win rate climbs monotonically from 29.8% in
the lowest predicted decile to 53.2% in the highest. And **net return is negative
in every single decile** (−14.6 to −21.9 bp). The reason is in the feature
importance: the top feature is `tp_sl_ratio`. The model learned **barrier
geometry** — a tighter take-profit relative to the stop produces more wins and
bigger relative losses — not direction. Spearman(predicted p, net P&L) = **+0.09**.

**2. Rank-IC measures the median; P&L is the mean.** In Study 2 the forecast is
genuinely good by every ranking metric and still loses, because on alt-perps the
mean return is driven by a fat right tail — short squeezes and pumps — which a
rank/sign objective ignores by construction. The clearest demonstration: the
**GRU head had the best rank-IC (0.046 test, 0.050 validation) and the worst
P&L**, while the encoder–decoder head had *negative* rank-IC and the best P&L.
The online learner's trust mechanism follows rank-IC, so it put **~85% of its
weight on the wrong head**.

---

## Results

### Cost attribution — the measurement that settles Study 1

<p align="center"><img src="phase5_backtest/equity_curves.png" width="880" alt="Out-of-sample walk-forward equity curves, 10,000 INR at 10x leverage, Delta Exchange perpetuals"></p>

₹10,000 at 10× leverage, out-of-sample walk-forward. The blue line is all primary
signals with no ML filter: **₹10,000 → ₹40**. The ML-filtered policies (orange,
green) lose far more slowly — the filter is doing real work — and still end below
where they started.

The decisive table is `phase5_backtest/cost_sensitivity.csv`, which re-runs the
chosen policy at multiples of the modelled fee:

| fee multiplier | total return | Sharpe | exp **net** bp | exp **gross** bp |
|---:|---:|---:|---:|---:|
| **0.0× (zero fee)** | **+13.0%** | **+1.10** | **+3.47** | +3.47 |
| 0.5× | −12.3% | −0.04 | +0.06 | +3.27 |
| **1.0× (actual)** | **−26.9%** | **−0.90** | **−2.69** | +3.70 |
| 1.5× | −38.3% | −1.71 | −5.82 | +3.80 |
| 2.0× | −49.5% | −2.71 | −8.57 | +4.25 |

Read the last column. **Gross edge is ~3.5 bp and stable across every row** — the
signal is doing the same thing throughout. What changes is the toll. The strategy
is profitable at zero fees and dead at real ones, so the research question was
never "is there a signal" but "is 3.5 bp enough against a 7–12 bp floor." It is
not, and no amount of model capacity changes that arithmetic.

Costs are modelled from the venue's published schedule, checked 2026-09-29:
taker 0.05%, maker 0.02%, plus **18% GST on the fee** — round trip 4.72 bp
(maker/maker), 8.26 bp (maker-in/taker-out), 11.80 bp (taker/taker). Slippage is
0.5–5 bp of half-spread by liquidity bucket plus square-root impact, and a maker
order counts as filled only if price trades **through** it by 1 bp.

### Does each layer earn its increment?

<p align="center"><img src="outputs/diagnostics.png" width="900" alt="Four-panel diagnostics: net Sharpe versus cost multiplier, permutation null, out-of-sample rank IC by walk-forward fold, and per-layer Sharpe attribution"></p>

Four panels, and the bottom-right one is the point of the whole study.

- **Top left** — net Sharpe is **+0.15 at zero cost** and negative at every real
  cost level. Same conclusion as Study 1, different venue and horizon.
- **Top right** — the best-in-hindsight variant beats all 20 permutation-null runs
  (p ≈ 0.048) where signals are reassigned across coins. Suggestive — and
  insufficient, see below.
- **Bottom left** — out-of-sample rank-IC by walk-forward fold: **positive in 22 of
  23 folds**. The forecast is real. This is not a broken model.
- **Bottom right** — **"does each layer earn its increment?"** The full ML ensemble
  scores **−0.42**. Plain **7-day momentum with no ML scores +0.89**. LightGBM
  alone −0.01, TCN alone −0.89, the hand-built 4-factor composite −1.54.

That last panel is the finding that matters for anyone deciding whether to build
this. **The ensemble does not beat the simplest baseline in the comparison**, so
by its own pre-stated test it fails to earn its complexity, and it is reported
here rather than quietly dropped.

### Walk-forward vs online learning — and the naive baseline that beat both

<p align="center"><img src="outputs/split_vs_walkforward.png" width="900" alt="Backtest 1 monthly walk-forward versus backtest 2 online recurrent learner against naive 7-day momentum, across train test and validation splits"></p>

Two architecturally unrelated approaches over the same window: a monthly
walk-forward LightGBM+TCN ensemble (orange) and a trade-by-trade **online
recurrent learner** (blue) that walks through time once, learning from each trade
as it matures. They end within three points of each other — **−17%** and **−14%** —
and fail in different places. The online learner leads until August 2026 then
loses 23% in validation; the walk-forward ensemble loses early and recovers late.

The green line is **naive 7-day momentum with no machine learning**: +30%, and the
only strategy positive in both later segments.

> **Why this chart is shown rather than buried:** it was not chosen in advance.
> Momentum was one of four naive baselines run through the identical optimiser and
> cost model, and it won. Presenting the ML result without it would be the
> single most misleading thing this repository could do.

### Why the "best variant" is not a result

29 variants were tried, and **all 29 are disclosed**. The best in hindsight —
LightGBM only, λ = 4, top 25 — returns **+14.7% at Sharpe +0.50** and beats the
permutation null at p ≈ 0.048.

It is still rejected, on three independent grounds:

| test | value | reading |
|---|---|---|
| Deflated Sharpe probability | **0.02** | after deflating for 29 trials, 2% chance the Sharpe reflects skill |
| Expected best-of-29 Sharpe under **pure noise** | **1.05** | noise alone would be expected to produce a *better* number than 0.50 |
| Probability of Backtest Overfitting | **PBO = 0.43** | the in-sample-best configuration underperforms out-of-sample 43% of the time |

A single p-value of 0.048 against one null is not evidence when 29 configurations
were searched. The multiple-comparison correction is the finding.

Study 1 applies the same discipline to its own holdout: 39 trades, −34.3%,
**DSR 5.0 × 10⁻⁵** after 80 trials, PSR vs zero 0.141, Sharpe 95% bootstrap CI
**[−17.4, +2.15]**, and the selected policy's −19.52 bp/trade against random
subsets' −19.49 bp — **p = 0.507**. The ML selection is statistically
indistinguishable from choosing trades at random.

### Signals vs a random-entry null

Every primary strategy is benchmarked against random entries with identical
barriers (`phase3_signals/null_benchmark.csv`) — the check that a signal is doing
anything at all:

| strategy | signal win rate | null win rate | signal net bp | null net bp |
|---|---:|---:|---:|---:|
| `xs_fade_gainers` | **50.7%** | 40.6% | −19.6 | −23.3 |
| `xs_bounce_losers` | — | 40.0% | — | −24.1 |
| `ou_residual` | — | 40.0% | — | −19.6 |
| `trend_breakout` | — | 32.6% | — | −20.1 |

The cross-sectional fade is **meaningfully better than chance** — 50.7% vs 40.6%
— and still lands ~16 bp short of breakeven. A signal can be real, measurable and
reproducibly better than random while remaining completely untradeable.

---

## Study 1 — minute-level meta-labelling, 6-phase pipeline

₹10,000 · fixed 10× leverage · Delta Exchange India perpetuals · most trades
closed inside 10–15 minutes.

| Phase | File | Job | Key methods |
|---|---|---|---|
| 1 | `phase1_features.py` | Re-grids minutes, flags stale bars, decides **per minute** which symbols are tradeable from trailing liquidity, builds ~60 trailing-only features, mechanically checks for look-ahead | realised variance, Parkinson range, semivariances, sample skew/kurtosis, rolling OLS, efficiency ratio, variance ratio, rolling beta, AR(1) → OU half-life |
| 2 | `phase2_regimes.py` | Volatility, trend, session, market-state and change-point regimes | Gaussian HMM with a **hand-written forward filter** — no Viterbi, no forward–backward, because smoothed state probabilities leak the future; Bayesian online change-point detection; random-walk null for the efficiency ratio |
| 3 | `phase3_signals.py` | 7 primary strategies, each **triple-barrier** labelled on the minute path with maker/taker fills, fees + GST and slippage; random-entry null | triple-barrier method, square-root impact law, sample-uniqueness weights |
| 4 | `phase4_ml.py` | **Meta-labelling**: LightGBM, XGBoost, LSTM, GRU, LSTM→GRU, GRU+MLP hybrid; walk-forward with 4-hourly fast and daily full retrains | purged CV + embargo, Optuna, isotonic/Platt calibration, AUC-weighted ensemble, cross-entropy with uniqueness weights, AdamW + one-cycle LR, gradient clipping |
| 5 | `phase5_backtest.py` | Account simulation: contract rounding, concurrency, liquidation check, daily loss stop, EV gate; **threshold chosen on the first half, reported on the untouched second** | expected value, deflated Sharpe, probabilistic Sharpe, stationary bootstrap, random-subset permutation test |
| 6 | `phase6_live.py` | Paper/live trader, candle updater, retrain loops, offline replay. **Refuses to start unless Phase 5 returns PASS** | shares `transform_inputs` with phases 1–4 to eliminate train/serve skew |

### The seven primary strategies

| Strategy | Regime it targets | Side | Hold cap |
|---|---|---|---|
| `xs_fade_gainers` | top-quintile 24h gainer, stretched above 1h VWAP, top of 1h range | short | 15 min |
| `xs_bounce_losers` | mirror image | long | 15 min |
| `vwap_reversion` | range regime, variance ratio < 1, >2σ from VWAP | fade | 12 min |
| `ou_residual` | beta-hedged residual vs BTC, OU half-life 3–60 min | fade | 15 min |
| `skew_reversal` | realised 1h skew > 2 with upside semivariance dominant | fade | 15 min |
| `trend_breakout` | trend regime (ER > 2× random-walk null), 60-min range break + volume | with trend | 90 min |
| `session_orb` | Asia / Europe / US open, 15-min opening-range breakout | breakout | 60 min |

### Model performance

| model | AUC | Brier | vs climatology 0.2444 |
|---|---:|---:|---|
| **ensemble** | **0.5987** | **0.2374** | better |
| LightGBM (full) | 0.5965 | 0.2382 | better |
| XGBoost (full) | 0.5957 | 0.2388 | better |
| GRU+MLP hybrid | 0.5926 | 0.2387 | better |
| LSTM→GRU | 0.5728 | 0.2417 | better |
| GRU | 0.5721 | 0.2413 | better |

Every model beats climatology on Brier score, and the **sequence models are the
weakest** — LSTM and GRU trail the gradient-boosted trees by ~0.02 AUC. Deep
learning did not earn its complexity here either.

### Persistence

Expectancy was measured across 53 strategy × symbol × regime × session cells.
Correlation between first-half and second-half expectancy: **−0.07**. Whatever the
primary signals capture does not persist from one half of the sample to the next,
which is the deepest reason the pipeline fails and the one no amount of
meta-labelling could have repaired.

---

## Study 2 — hourly cross-section, 276 perpetuals

**Point-in-time universe, survivorship handled explicitly:** 276 perpetuals —
250 live and **26 delisted** — hourly OHLCV plus hourly funding, 2024-06-01 →
2026-11-14. 49 tokenised-stock and gold contracts excluded, leaving 227 crypto
perps. Listed ≥ 30 days, traded in ≥ 90% of the last 168 hours, ranked by trailing
7-day dollar volume: top 80 to learn from, top 40 to trade.

> The universe design is spelled out at length in `coindcx_config.py`, which argues
> the case for downloading the **entire 498-instrument board** rather than
> pre-selecting: *a filter applied inside the walk-forward is a model decision and
> is tested out-of-sample; the same filter applied once, up front, is an assumption
> that never gets tested.* The file cites a concrete case from this work where
> exactly that defect turned a **+12.7% stat-arb result into −14.6%**.

| Layer | Method |
|---|---|
| Factor model | EW market factor, EWMA beta, idiosyncratic residuals |
| Stochastic processes | Ornstein–Uhlenbeck s-score of cumulative residual (AR(1) → κ, m, σ_eq); Hurst exponent by variance scaling |
| Volatility | Parkinson range vol, term structure, vol-of-vol, semivariance asymmetry |
| Flow / liquidity | Close-location signed volume (OFI proxy), Amihud illiquidity, volume surprise |
| Funding | level, 24h / 168h means, change |
| Network momentum | catch-up to the 8 most-correlated peers |
| Regimes | 3-state Gaussian HMM (Baum–Welch), **forward-filtered only** |
| ML / DL | LightGBM on a cross-sectional rank target; multi-scale Inception-TCN (dilations 1, 2, 4, channel attention) with GMADL + pairwise ranking loss |
| Portfolio | convex programme `max α'w − λc'|Δw|` s.t. `‖L'w‖ ≤ σ`, dollar- and beta-neutral, 15% name cap, gross ≤ 2 |
| Risk | 20% vol target scaled by P(turbulent regime); GPD tail fit |

Decision every 4 hours, forecast horizon 24 hours, fills at the next bar's open.

### Performance attribution

| | Strategy (net) | Before costs | BTC buy & hold | EW top-30 perps |
|---|---|---|---|---|
| Total return | **−17.3%** | +3% | −27% | −73% |
| Sharpe | **−0.42** | +0.18 | −0.17 | −0.57 |
| Volatility | 19.6% | | 43% | 75% |
| Max drawdown | −35.5% | | −54% | −80% |

Per year: **+8.9% price P&L, −5.3% funding, −11.9% trading costs.** Turnover 0.32×
equity/day, ~3.3-day holding, average gross 0.52×, beta to BTC 0.05. Sharpe 95%
bootstrap interval −1.91 to +1.11.

Three independent reasons the forecast does not become money:

1. The top-minus-bottom quintile spread earns ~22 bp/day against ~630 bp/day of
   volatility — **gross Sharpe ≈ 0.6 before any cost**.
2. The signal shorts coins with deeply negative funding, where shorts *pay*:
   **−5 bp/day**. A funding-carry adjustment was tried and made things **worse in
   every configuration** (Sharpe −0.7 to −1.1): negative-funding coins keep falling.
3. The median-vs-mean problem described at the top.

**Execution assumptions were verified, not assumed.** Against 18,014 fills of
1-minute data over the last 90 days, a 1-minute delay or a 5-minute TWAP changes
cost by **< 0.5 bp per unit traded** — so the hourly fill assumption is not what
drives the result. **Tails were measured too:** GPD shape ξ = 0.24, giving a 99.9%
hourly VaR of 1.13% against 0.64% under a Gaussian — tails ~1.8× fatter than
normal.

---

## Validation

Applied across both studies — this is the part worth auditing:

- **purged walk-forward with embargo** — no training observation overlaps a test
  label's barrier window
- **triple-barrier labels** with sample-uniqueness weights, so overlapping labels
  do not count as independent evidence
- **probability calibration** — isotonic/Platt, verified against climatology
- **deflated Sharpe ratio** and **probabilistic Sharpe**, deflated for the number
  of trials actually run (80 in Study 1, 29 in Study 2)
- **Probability of Backtest Overfitting** via combinatorially symmetric CV
- **permutation nulls** — random-entry barriers in Study 1, signals reassigned
  across coins in Study 2
- **random-subset selection test** — does the ML filter beat choosing the same
  number of trades at random? (p = 0.507: no)
- **stationary block bootstrap** confidence intervals on Sharpe
- **naive baselines through the identical optimiser and cost model** — the
  "earn your increment" test
- **live-path parity** — replaying history through `phase6_live.py` reproduces
  **101 exact signal matches with 0 unexplained mismatches**, so the deployed code
  path and the backtest are the same computation

---

## Reproduce

```bash
git clone https://github.com/masa12012004/crypto-futures-metalabeling-research.git
cd crypto-futures-metalabeling-research
pip install -r requirements.txt

cp .env.example .env     # add your own Delta API credentials; .env is gitignored
```

> **Credentials.** No key or secret is committed anywhere in this repository.
> Everything is read from environment variables via `.env`, which `.gitignore`
> blocks. `GET /v2/products` is public, so the fetch scripts run with the fields
> left blank. If you do add a key: whitelist your egress IP and grant **read-only**
> scope unless you intend to trade with it.

**Study 1 — six phases, in order:**

```bash
python phase1_features.py                      # ~3 min
python phase2_regimes.py                       # ~1.5 min
python phase3_signals.py                       # ~30 s
python phase4_ml.py --tune-every-days 7        # ~60 min on 2 CPU cores
python phase5_backtest.py                      # ~1 min
python phase6_live.py replay --start 2026-09-20 --days 0.25   # offline test of the live path
python phase6_live.py trade                    # PAPER trading (refuses to start on a FAIL verdict)
```

Each phase writes only to its own folder; every parameter lives in `config.py`.

**Study 2 — hourly cross-section:**

```bash
python research/fetch_hourly.py
python research/s1_panel.py      # panel construction, point-in-time universe
python research/s2_features.py   # factor model, OU, Hurst, funding, network momentum
python research/s3_models.py     # LightGBM + Inception-TCN
python research/s4_backtest.py   # convex portfolio, costs, funding
python research/s5_report.py     # metrics, figures
python research/s6_online_rnn.py # trade-by-trade online recurrent learner
python research/s7_compare.py    # the two approaches side by side
```

**Market data is not redistributed here.** The fetch scripts pull it from the
venue's public endpoints; `data_quality_report.csv` and
`delta_coindcx_matched.csv` document the universe and its integrity checks.

---

## Honest limitations

1. **90 days is one market regime** (Study 1). Walk-forward validation on it is
   necessary, not sufficient. Study 2's 2.4 years is better and still short for
   crypto.
2. **OHLCV cannot see the order book.** Maker fills are modelled conservatively
   (trade-through by 1 bp), but queue position and real spreads are unknown. Study
   2's spreads are a **single snapshot from 2026-11-14 applied to all history**,
   with delisted symbols assumed at 10 bp half-spread.
3. **Funding is not charged in Study 1's backtest.** For ≤15-minute trades that
   rarely straddle an 8-hourly funding time the effect is small; for the 90-minute
   trend bucket it is not zero. Study 2 accrues it hourly.
4. **Stop fills are optimistic in a crash.** Stops fill at the stop, or at the bar
   open on a gap, minus ≤25 bp slippage. In a thin book this is wrong: one observed
   case (LABUSD, 2026-07-23 22:13) printed 11% under entry **inside one minute**,
   and at 10× leverage a ~9.5% adverse fill is a liquidation.
5. **One random seed per neural model** in Study 2 — the DL results carry seed
   variance that is not quantified.
6. **Minimum contract sizes are ignored** in Study 2. At ₹10,000 capital, 40
   positions at ~0.5× gross are below minimum lot size on several contracts, so
   that configuration is not literally executable.
7. **Live order endpoints are untested.** Written against the venue's v2 docs but
   never exercised from the build environment.

### What I would check first, as a reviewer

**(a)** Whether Study 1's −0.5 bp gross edge is within the noise band of its own
cost model — if the slippage estimate is off by a basis point the "no directional
edge" conclusion is softer than stated. **(b)** Whether Study 2's naive-momentum
baseline survives its own multiple-comparison correction: it was one of four
baselines, so its +0.89 deserves the same deflation applied to the ML variants,
and that deflation is **not** computed here. **(c)** The single-snapshot spread
assumption, which flatters every historical period in which liquidity was thinner
than it is today.

---

## Repository layout

```
.
├── config.py / common.py / delta_client.py     configuration, shared helpers, REST client
├── coindcx_config.py                           498-instrument board + the look-ahead argument
├── fetch_delta_ohlcv.py / fetch_delta_futures.py / match_universe.py
├── phase1_features.py … phase6_live.py         Study 1, six phases
├── research/
│   ├── s1_panel.py … s15_1m.py                 Study 2 pipeline + online RNN + extensions
│   └── paper_notes.md                          literature notes behind every layer
├── phase1_features/ … phase5_backtest/         Study 1 outputs: logs, tables, figures
│   ├── metrics.json, calibration.csv, lift_by_decile.csv, feature_importance.csv
│   ├── cost_sensitivity.csv, random_selection_test.csv, null_benchmark.csv
│   └── validation.json                         the FAIL verdict and the rule that produced it
├── outputs/                                    Study 2 outputs
│   ├── RESULTS.md                              the written verdict
│   ├── comparison_table.csv                    all variants, all three segments
│   └── *.png                                   the figures above
├── .env.example                                credential template — no values
└── STRATEGY_README.md                          Study 1 in full detail
```

Logs, metrics, tables and figures are committed so every number above is checkable
without running anything. Large intermediates — feature parquets, event tables,
out-of-fold predictions, trained models — are gitignored and regenerated.

---

## Method references

López de Prado, *Advances in Financial Machine Learning* — triple-barrier labelling,
meta-labelling, purged/embargoed CV, sample uniqueness, PBO, deflated Sharpe.
Bailey & López de Prado (2014) — the deflated and probabilistic Sharpe ratio.
Politis & Romano (1994) — stationary bootstrap.

Study 2's layers are built from a reading list documented in
`research/paper_notes.md`, including Kakushadze (1811.07860) on factor models,
Tarnopolski (1707.03746) on Hurst estimation, Guo–Härdle–Tao (2108.11921) on
network momentum, Koki et al. (1909.10957) on HMM regimes, and Bieganowski
(2602.00776) on order-flow imbalance and GMADL.

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice, and explicitly not a deployable strategy.** Both studies
conclude FAIL. Every figure is historical, and the live code path refuses to trade
on the verdict its own validation produced.
