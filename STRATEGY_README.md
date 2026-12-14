# Delta Exchange short-horizon futures strategy — 6-phase pipeline

Capital ₹10,000 · fixed 10x leverage (₹1 lakh max notional) · Delta Exchange India perpetuals
Target: most trades closed within 10–15 minutes; longer holds (≤90 min) allowed for the trend bucket.

## Run order

```powershell
pip install -r requirements.txt

python phase1_features.py                     # ~3 min   -> phase1_features/
python phase2_regimes.py                      # ~1.5 min -> phase2_regimes/
python phase3_signals.py                      # ~30 s    -> phase3_signals/
python phase4_ml.py --tune-every-days 7       # ~60 min on 2 CPU cores -> phase4_models/
python phase5_backtest.py                     # ~1 min   -> phase5_backtest/
python phase6_live.py replay --start 2026-09-20 --days 0.25   # offline test of the live path
python phase6_live.py trade                   # PAPER trading on live data (terminal 1)
python phase6_live.py retrain-daily --loop    # daily full retrain (terminal 2)
```

Every phase writes only to its own folder. Every parameter lives in `config.py`.

## What each phase does

| Phase | File | Job | Key maths |
|---|---|---|---|
| 1 | `phase1_features.py` | Re-grids minutes, flags stale bars, decides *per minute* which symbols are tradeable from trailing liquidity, builds ~60 trailing-only features. Mechanically checks for look-ahead. | log returns, realised variance, Parkinson range, semivariances, sample skew/kurtosis, rolling OLS, efficiency ratio, variance ratio, rolling beta, AR(1) → OU half-life |
| 2 | `phase2_regimes.py` | Volatility, trend, session, market-state and change-point regimes. | Gaussian HMM with a hand-written **forward filter** (no Viterbi/forward-backward look-ahead), Bayesian online change-point detection, random-walk null for the efficiency ratio |
| 3 | `phase3_signals.py` | 7 primary strategies, each triple-barrier labelled on the minute path with maker/taker fills, fees + GST, slippage. Random-entry null benchmark. | triple-barrier method, sqrt impact law, sample-uniqueness weights |
| 4 | `phase4_ml.py` | Meta-labelling: LightGBM, XGBoost, LSTM, GRU, LSTM→GRU, GRU+MLP hybrid. Walk-forward with **4-hourly fast** and **daily full** retrains, purging + embargo, Optuna, isotonic/Platt calibration, AUC-weighted ensemble. | purged CV, calibration, cross-entropy with uniqueness weights, AdamW + one-cycle LR, gradient clipping |
| 5 | `phase5_backtest.py` | ₹10k at 10x account simulation: contract rounding, concurrency, liquidation check, daily loss stop, EV gate. Threshold chosen on first half, reported on untouched second half. | expected value, deflated Sharpe, probabilistic Sharpe, stationary bootstrap, random-subset permutation test |
| 6 | `phase6_live.py` | Paper/live trader, candle updater, 4h fast retrain in a subprocess, daily full retrain loop, offline replay. Live refuses to start unless phase 5 says PASS. | same code path as phases 1–4 (`transform_inputs` is shared) |

## The seven primary strategies

| Strategy | Regime it is built for | Side | Hold cap |
|---|---|---|---|
| `xs_fade_gainers` (your friend's method) | top-quintile 24h gainer, stretched above 1h VWAP, top of 1h range | short | 15 min |
| `xs_bounce_losers` | mirror | long | 15 min |
| `vwap_reversion` | range regime, variance ratio < 1, >2σ from VWAP | fade | 12 min |
| `ou_residual` | beta-hedged residual vs BTC, OU half-life 3–60 min | fade | 15 min |
| `skew_reversal` | realised 1h skew > 2 with upside semivariance dominant (pump) or mirror | fade | 15 min |
| `trend_breakout` | trend regime (ER > 2× random-walk null), 60-min range break + volume | with trend | 90 min |
| `session_orb` | Asia / Europe / US open, 15-min opening-range breakout | breakout | 60 min |

## Costs used (Delta India, checked 2026-09-29)

Taker 0.05%, maker 0.02% of notional, + 18% GST on the fee. Round trip: maker/maker 4.72 bp,
maker-in/taker-out 8.26 bp, taker/taker 11.80 bp. Slippage on taker legs: 0.5–5 bp half-spread by
liquidity bucket + square-root impact. A maker order counts as filled only if price trades
**through** it by 1 bp.

## Results of the first full run (data 2026-06-30 → 2026-09-28)

**Verdict: FAIL. Do not trade this live.** `phase6_live.py trade --live` refuses to start on this verdict.

| Stage | Result |
|---|---|
| Universe | 9 symbols tradeable >50% of minutes (BTC, ETH, SOL, XRP, PAXG, AKE, BEAT, DOGE, ZEC) |
| Primary signals, no ML | 32,916 fills · win 41.9% · **net −19.4 bp/trade** (gross −12.4, fees 7.0) · 57% ≤10 min, 93% ≤15 min |
| Where the loss comes from | Taker mode: gross ex-slippage **−0.5 bp** → no directional edge; all losses are fees + slippage. Maker mode: **−8.7 bp adverse selection** on filled limit orders |
| vs random entries | Signals ≈ random with the same barriers. Friend's fade: win 50.7% vs 40.6% random, net −19.6 vs −23.3 bp: better than chance, ~16 bp short of breakeven |
| ML out-of-sample AUC | ensemble 0.599 · LightGBM 0.597 · XGBoost 0.596 · GRU+MLP hybrid 0.593 · LSTM 0.576 · GRU 0.572 · LSTM→GRU 0.573 |
| Calibration | good (Brier 0.2374 vs 0.2444 climatology; predicted ≈ realised win rate per decile) |
| Lift | win rate rises 30% → 53% across predicted deciles, but **net return is −15 to −22 bp in every decile** |
| Why | top feature is `tp_sl_ratio`: the model learns barrier geometry (small target ⇒ more wins, bigger relative losses), not direction. Spearman(p, net P&L) = +0.09 |
| Persistence | 53 strategy×symbol×regime×session cells: corr(first-half expectancy, second-half) = −0.07 |
| Holdout 2026-09-05 → 09-28 | chosen policy (hybrid, EV > 3 bp, picked on first half): 39 trades, **−34.3%**, max DD −49%, win 46%, net −19.5 bp; random subsets −19.5 bp (p = 0.51); deflated Sharpe 0.0003 |
| All signals, no ML filter | ₹10,000 → ₹40 over the out-of-sample period |
| Zero-fee counterfactual | +13% — the ML selection finds ~3.5 bp gross, which the ~7–12 bp cost floor eats |
| Live-path parity | replaying history through `phase6_live.py`: 101 exact signal matches, 0 unexplained mismatches (the rest are cooldown/cold-start alignment) |

## Honest limitations

* 90 days of history is one market regime sample. Walk-forward validation on it is necessary, not
  sufficient.
* OHLCV cannot see the order book. Maker fills are modelled conservatively (trade-through), but queue
  position and real spreads are unknown. Paper-trade before trusting any backtest number.
* Funding (8-hourly) is not charged in the backtest. For ≤15-minute trades that rarely straddle a
  funding time the effect is small; for 90-minute trades it is not zero.
* Stop-losses are modelled as filling at the stop (or the bar open on a gap) minus ≤25 bp slippage.
  In a thin book during a crash (e.g. LABUSD 2026-07-23 22:13, low 11% under entry inside one minute)
  a real stop-market can fill much worse, and at 10x a ~9.5% adverse fill is a liquidation.
* Live order endpoints (leverage, stop orders) are written against Delta's v2 docs but could not be
  exercised from the build environment. Watch `phase6_live/orders.log` on first use.
