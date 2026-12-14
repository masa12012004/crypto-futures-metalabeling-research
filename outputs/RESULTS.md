# Crypto-perp selection strategy on Delta Exchange India — design, two backtests, verdict

Generated 2026-11-14. All numbers are net of taker fee (5 bps + 18% GST), half the quoted spread per symbol,
and hourly funding, unless marked "before costs".

## Verdict

**No version of this strategy is deployable.** The models forecast the cross-section of returns out-of-sample
(rank-IC ≈ 0.05, positive in 22 of 23 test months), but that does not turn into money on this venue:
the pre-specified strategy lost 17% in 22 months, and no variant is profitable in all three of the
train / test / validation segments.

## Data

- 276 perpetuals (250 live + 26 delisted, to avoid survivorship bias), hourly OHLCV + hourly funding, 2024-06-01 → 2026-11-14.
- 49 tokenised-stock / gold contracts excluded; 227 crypto perps remain.
- Point-in-time universe: listed ≥ 30 days, traded in ≥ 90% of the last 168 hours, ranked by trailing 7-day dollar volume. Top 80 to learn from, top 40 to trade.
- 1-minute bars (last 90 days) used only to check execution assumptions.

## Strategy (hybrid of the papers in `arxiv_papers/02_crypto_futures`)

| Layer | Method | Source papers |
|---|---|---|
| Factor model | EW market factor, EWMA beta, idiosyncratic residuals | Kakushadze 1811.07860; Brigida 2601.07664 |
| Stochastic processes | Ornstein–Uhlenbeck s-score of cumulative residual (AR(1) → κ, m, σ_eq); Hurst exponent by variance scaling | Tarnopolski 1707.03746; Tang 2402.11930; Lebiedź 2606.04574 |
| Volatility | Parkinson range vol, term structure, vol-of-vol, semivariance asymmetry | 1909.04903, 2004.11674, 2010.07402 |
| Flow / liquidity | Close-location signed volume (OFI proxy), Amihud, volume surprise | Bieganowski 2602.00776; Wang 2506.05764 |
| Funding | level, 24h/168h means, change | 1912.03270; He et al. 2212.06888 |
| Network momentum | catch-up to the 8 most-correlated peers | Guo–Härdle–Tao 2108.11921 |
| Regimes | 3-state Gaussian HMM (Baum–Welch), forward-filtered only | Koki et al. 1909.10957, 2011.03741 |
| ML | LightGBM on a cross-sectional rank/z target | Yang 2512.08124; Bysik 2606.00060 |
| DL | Multi-scale Inception-TCN (dilations 1,2,4, channel attention), GMADL + pairwise ranking loss | Yousefnezhad 2608.26174; Bieganowski 2602.00776 |
| Portfolio | Convex programme: max α'w − λc'|Δw| s.t. ‖L'w‖ ≤ σ budget, dollar- and beta-neutral, name cap 15%, gross ≤ 2 | cost-aware filter of Bysik 2606.00060; Grinold α = IC·σ·z |
| Risk | 20% vol target, scaled down by P(turbulent regime); GPD tail fit | Cheng et al. 2102.04591 |
| Validation | purged walk-forward, block bootstrap, permutation null, PBO, deflated Sharpe | Gort 2209.05559; Farzulla 2601.20336; Pang 2611.01951 |

Decision every 4 hours; forecast horizon 24 hours; fills at the next bar's open.

## Backtest 1 — monthly walk-forward (LightGBM + TCN), Jan 2025 → Nov 2026

| | Strategy (net) | Before costs | BTC buy & hold | EW top-30 perps long |
|---|---|---|---|---|
| Total return | **−17.3%** | +3% | −27% | −73% |
| CAGR | −9.7% | | −15.5% | −50.6% |
| Sharpe | **−0.42** | +0.18 | −0.17 | −0.57 |
| Volatility | 19.6% | | 43% | 75% |
| Max drawdown | −35.5% | | −54% | −80% |

- Per year: +8.9% price P&L, −5.3% funding, −11.9% trading costs. Turnover 0.32× equity/day, ~3.3-day holding, average gross 0.52×.
- Sharpe 95% bootstrap interval: −1.91 to +1.11.
- Out-of-sample rank-IC: ensemble 0.048 (t ≈ 8), LightGBM 0.040, TCN 0.041.
- Beta to BTC 0.05.
- GPD tail: shape ξ = 0.24; 99.9% hourly VaR 1.13% vs 0.64% under a Gaussian — tails ~1.8× fatter than normal.
- 1-minute execution check (last 90 days, 18,014 fills): a 1-minute delay or a 5-minute TWAP changes cost by < 0.5 bp per unit traded — the hourly fill assumption is not what drives the result.

### Why a real forecast loses money
1. The top-minus-bottom quintile spread earns ~22 bps/day against ~630 bps/day of volatility: gross Sharpe ≈ 0.6 before any cost.
2. The signal shorts coins with deeply negative funding (shorts pay): −5 bps/day.
3. Rank-IC measures the *median*; P&L is the *mean*. On these alts the mean is driven by a fat right tail (short squeezes, pumps), which a rank/sign objective ignores.

### Variants (29 tried — all disclosed)
- Best in hindsight: LightGBM only, λ = 4, top 25 → Sharpe +0.50, +14.7%. It beats all 20 permutation-null runs (p ≈ 0.048), **but** the deflated Sharpe probability is 0.02 and the expected best-of-29 Sharpe under pure noise is 1.05; PBO = 0.43. It is not distinguishable from selection luck.
- Funding-carry adjustment of alpha: **worse** in every configuration (Sharpe −0.7 to −1.1). Negative-funding coins keep falling.
- Naive baselines through the same optimiser: 24h reversal −1.71, low-vol −0.93, 4-factor composite −1.54, **7-day momentum +0.89 (+30%)**. The ML ensemble does not beat plain momentum, i.e. it fails the "earn your increment" test.
- Costs: Sharpe is +0.15 even at zero trading cost, so costs are not the only problem.

## Backtest 2 — trade-by-trade online recurrent learner, 60 / 30 / 10 split

One network (BiLSTM encoder + GRU encoder + GRU encoder–decoder rolling out the next 6 × 4h path) walks through time once.
At each decision it first learns from the trades that matured 24h earlier (gradient step weighted toward trades taken and
toward mistakes, replay of past trades prioritised by error, multiplicative-weights trust in each of the three heads,
running realised IC that sets risk), then predicts and trades. Learning carries from train into test and into validation.

Segments: train 2024-07-01 → 2025-12-02, test → 2026-08-19, validation → 2026-11-14.

| Strategy | Train | Test | Validation |
|---|---|---|---|
| **Online RNN brain** | +1.2% (Sharpe +0.13) | +7.7% (+0.65) | **−23.4% (−4.02)** |
| RNN brain, λ = 4 | −2.9% (−0.16) | +1.7% (+0.22) | −11.8% (−2.13) |
| Encoder–decoder head alone | +39.8% (+1.72) | +27.8% (+1.68) | −5.5% (−1.11) |
| BiLSTM head alone | +4.8% (+0.30) | −13.4% (−0.79) | +11.5% (+2.32) |
| GRU head alone | −29.9% (−1.32) | −12.0% (−0.88) | −8.0% (−1.22) |
| Backtest 1 (as specified), same windows | −16.8% (−1.03) | −7.0% (−0.37) | +6.9% (+1.50) |
| Backtest 1 best-in-hindsight variant | 0.0% (+0.08) | −5.0% (−0.30) | +20.7% (+3.53) |
| Naive 7-day momentum | −9.3% (−0.58) | +22.4% (+1.53) | +17.2% (+4.36) |

(Backtest-1 "train" column covers Jan–Dec 2025 only, since its first out-of-sample month is Jan 2025.)

- The brain's rank-IC *rose* through the segments (0.018 → 0.034 → 0.042) while its P&L collapsed in validation.
- The GRU head had the best rank-IC (0.046 test, 0.050 validation) and the worst P&L; the encoder–decoder head had negative rank-IC and the best P&L. Same median-vs-mean disconnect as backtest 1.
- The trust mechanism followed rank-IC and so put ~85% weight on the GRU head — the wrong one.

## Comparison

- Over the common window (Jan 2025 → Nov 2026) the two approaches end within 3 points of each other: −14% (online RNN) vs −17% (walk-forward).
- They fail in different places: the online learner was ahead until August 2026 and then lost 23% in the validation segment; the walk-forward ensemble lost early and recovered a little late.
- The only thing positive in both later segments is naive 7-day momentum, which was one of four naive baselines and was not chosen in advance.

## What I would do next (not done)
- Retrain with a mean-oriented objective (simple-return regression / top-decile payoff) instead of rank/GMADL, with the label net of funding.
- Test cross-sectional momentum as its own pre-registered hypothesis on a venue with deeper books (the same signals on Binance/Bybit perps face ~1/5 the spread).
- Paper-trade forward before any capital, per the backtest → paper → live ladder (2609.34510).

## Caveats
- Spreads are a single snapshot (2026-11-14) applied to all history; delisted symbols assumed 10 bps half-spread.
- Funding is accrued hourly pro-rata from Delta's `FUNDING:` candles (assumed % per 8h).
- One random seed for each neural model.
- Minimum contract sizes are ignored; with ₹10,000 capital, 40 positions at ~0.5× gross are below minimum lot size on several contracts.

## Files
- `research/s1_panel.py` … `s7_compare.py` — full pipeline (panel → features → models → backtest → report → online RNN → comparison)
- `outputs/equity_curve.png`, `diagnostics.png`, `split_equity_curve.png`, `split_vs_walkforward.png`
- `outputs/metrics.json`, `comparison.json`, `comparison_table.csv`, `equity_curve.csv`
