# Paper-by-paper reading notes (full text, 02_crypto_futures)

Format: what the paper actually does / numbers that matter / what we take (USE) or leave (SKIP) for the Delta perp strategy.

## 2611.01951 — Cryptocurrency Trend Factor Revisited (Pang, Wang 2026)
- Audits CTREND (28 price/volume technical indicators -> cross-sectional ranks -> per-indicator regressions averaged over 52 weeks -> elastic-net (mix 0.5) keeps positive-coefficient components -> average forecast; long top quintile, short bottom; weekly).
- After fixing look-ahead only: mean 4.07% -> 4.25%/wk but Sharpe 2.08 -> 1.48 (risk was hidden). After full correction: Sharpe 0.01 in full universe, 1.21 if one bad-data coin excluded.
- WHY it dies: value-weighted extreme quintiles concentrate. Largest short > 10% weight in 315/337 weeks, > 25% in 217; top-3 shorts median 61% of leg. Single short squeezes (+700%, +210% in a week) cost -350 to -555 points. Forecast correlation between implementations 0.99 yet leg overlap only 0.54-0.62: membership/weights, not the forecast, drive P&L.
- Momentum keeps independent value: after correction, retaining momentum is worth more (V_MOM 0.0197) than adding trend (V_CT 0.0012).
- Holding period: 1-week works (alpha 1.46%/wk); 4-week fixed-member alpha intervals all include zero. Trend attenuation is larger after a negative 12-week market return.
- Costs 30-60 bps/side kill the unexcluded version; short-leg capacity median ~$7k at 5% participation.
- USE: (1) hard per-name cap and equal-ish weights, esp. on shorts; (2) asymmetric short risk control (squeeze stop); (3) weekly horizon, not monthly; (4) market-state conditioning (12-week market return); (5) combine many indicator forecasts by rank + positive-coefficient elastic net; (6) S^2 increment = alpha^2/Var(eps): judge a new signal by alpha over *residual* risk, not by alpha.

## 2102.04591 — Liquidation, Leverage and Optimal Margin (Cheng, Deng, Wang, Yu 2021)
- GEV fit to block maxima/minima of price changes (blocks: 48h for 1h bars, 8h for 5m bars). All tails Frechet (tau > 0), fatter at higher frequency (tau 0.39-0.45 at 5m, 0.14-0.31 at 1d).
- Margin for margin-call probability p: MD = mu + (sigma/tau) * ((-ln(1-p))^(-tau) - 1) (their sign convention written as mu + sigma/tau*(1 - (-ln(1-p))^tau) with tau sign flipped).
- BTC, p = 1%: 1h monitoring margin ~10-12.5% (8-10x); 8h ~15-21% (5-7x); 1d ~21-33% (3-5x). p = 0.1%: 1h 21-30% (3-5x). Normal assumption understates margin by >= 2x.
- Liquidated traders used ~60x; daily liquidations 3.5% (long) / 1.9% (short) of open interest.
- USE: per-coin, per-side GEV leverage ceiling: L_max = 1 / MD(p). The 10x user cap is only reachable on the calmest names; this is the hard ceiling of the "probability meter".

## 2606.00060 — ML Bitcoin Trading Under Transaction Costs (Bysik, Slepaczuk 2026)
- Hourly BTC/USDT perp, 2018-2025, 27 walk-forward folds (12m train / 3m val / 3m test, retrain on train+val). XGBoost vs LSTM vs iTransformer; target = next-hour log return; cost 10 bps per unit turnover.
- Naive sign rule: gross positive (XGB +73%/yr, iTransformer +182%/yr L/S) -> net -64% to -99%/yr. Turnover kills it (10k-18k trades). 24h momentum on BTC also dies net (-46%/yr).
- Cost-aware filter: change position only if |forecast| > lambda * c * |pos* - pos_prev|, lambda = 2. Trades 10,619 -> 251; ARC -64% -> +65%, Sharpe 1.09. Works for all lambda in 0.5..5 (long-only); L/S best at lambda = 1.
- But: not significantly better than buy-and-hold (dSR 0.27, CI [-0.46, 0.95]); 16/27 folds profitable, median fold ARC 8%; 74% of folds < 20 trades.
- XGBoost > LSTM > iTransformer descriptively (not significant). MSE > MAE (p ~ 0.09). TA features help (Holm-significant at 72h blocks), EGARCH features do not add robustly. Model selector (loss / IC / trading metric) does not matter significantly.
- Feature selection: 94 TA candidates (RSI, ROC, dist-to-SMA, MACD, ATR ratio, rolling std, Bollinger pos, VWAP dev, OBV slope, MFI over 3..336h) -> 10 groups -> pick per group by |Spearman| rank averaged over 4 sequential train blocks.
- Stated future work: adaptive threshold varying with volatility / liquidity / recent model calibration  <- this is exactly the "probability meter".
- USE: forecast-magnitude vs cost gate (already in our optimizer as lambda; make it calibration-adaptive); MSE-on-return objective beats direction objectives here (supports switching away from rank/GMADL); min-trade-count rule (>= 20) before believing any variant; block-stable feature selection.
- (Part 3 of the text = fold-by-fold appendix tables only; not read line by line.)

## 2608.26174 — Multi-Scale TCN with Profit-Optimized Thresholds (Yousefnezhad et al. 2026)
- Daily BTC, target = 1{7-day forward return > 5%} (26% positives); 60-day input windows of market + on-chain + sentiment; 5 expanding folds x 100 test days (only 500 test days).
- Model: 3 InceptionTCN blocks (1x1 bottleneck halves channels -> parallel dilations 1,2,4 -> 1x1 fusion -> residual), channel attention, adaptive average pooling, dropout 0.34; pairwise hinge ranking loss (margin 1) as AUC surrogate.
- AUC 0.632 vs TCN 0.569, TCN+GRU 0.531, XGBoost 0.501, LSTM 0.459, RF 0.363. **Adding a GRU after the TCN made it worse.**
- Profit threshold: tau* = argmax TP*g - (TP+FP)*c on validation (g = 5%, c = 0.1%). Weakness: the optimum is tau = 0.11 with 100% recall and 19% precision, i.e. it trades almost always because the profit function has no loss term for false positives beyond cost. Not a real P&L.
- USE: classify "economically significant move" (|ret| > k * cost) rather than direction; choose the trade/no-trade probability threshold by maximising realised net profit on past trades. FIX their flaw: the payoff of a false positive must be its realised (negative) return, not just the fee.

## 2609.34510 — Can AI Make Money in Crypto? Backtest -> paper -> live (Yu et al. 2026)
- 32 methods (24 ML on Alpha52 factors, RL, LLM, agents), 10 large caps on OKX, top-k long-only for ML. Train 2021-23, validate 2024, test 2025; paper 2026-06-04..09-21; live 2026-08-24..09-21.
- Backtest 2025: 23/24 ML profitable (TCN Sharpe 1.62, GATS +72%); every RL/LLM/agent method lost.
- Paper trading: reversal. ML median return +36% -> -9.8%; only XGBoost and LSTM stayed positive; TCN -33%, TabNet -51%, MLP -47%.
- Live (real money, 4 weeks): 1 of 4 profitable, all four negative alpha, none beat BTC (+11.6%). Live slippage ~1.9 per mille vs 0.31 in paper (6x); order-value deviation 2x.
- Backtest vs paper on the *same* dates still differs by 6 pp return / 0.62 Sharpe on average.
- USE: no result is believable until paper-traded; budget ~2 bps extra slippage per fill over what a simulator shows; rank methods by alpha vs BTC, not raw return. Honest prior: backtest winners among ML models mostly do not persist.

## 2212.06888 — Fundamentals of Perpetual Futures (He, Manela, Ross, von Wachter, v7 2026)
- Theory: with funding function Phi(premium), no random-maturity arbitrage iff F = S / (1 - Phi^-1(r)), i.e. funding rate = risk-free rate. Binance: Phi(p) = k*p + clamp(i - k*p, -0.05%, +0.05%), k = 1, i = 0.01%/8h. With round-trip cost C the perp sits in a band [lam*S - C, lam*S + C]. Deviation measure rho = k*(F-S)/F + sgn(i - r)*g - r (annualised).
- Facts (BTC, ETH, BNB, DOGE, ADA, hourly 2020-2024): mean |rho| 52-90%/yr; rho mostly positive (perp rich); rho correlated 0.5-0.9 across coins but only ~0.0-0.1 with spot returns; falls ~22 pp/yr; after 2022 mean rho ~0.1-0.2.
- Clamp binds 36-45% of hours; 42-50% of settlements are exactly the interest component (0.01%/8h) -> "funding = 0.01%" is uninformative; only the out-of-clamp part carries signal.
- Spot-perp convergence trade: Sharpe 3.3 (BTC) to 6.6 (BNB) at retail maker fees incl. spreads; 75-90% of profit is price convergence, not funding carry. Static carry (long spot / short perp, hold) only Sharpe 2.2 BTC, negative for BNB. Needs a spot leg + maker fills: NOT available to us on Delta India perps-only.
- Drivers: rho rises with trailing 120-day return (extrapolative leverage demand), falls with volatility; order-flow impact on premium is 3x larger when |premium| is already in the top tercile (arbitrage capacity binding).
- Perp effective spreads on Binance: BTC 0.11 bp, ETH 0.18, BNB 0.44, DOGE 1.35, ADA 2.12 median; 10x wider in stress (5.95 bp BTC on 12 Mar 2020).
- USE: (1) funding/premium as a *crowding state variable* for the meter, using only the out-of-clamp excess |funding - 0.01%/8h|; (2) high positive premium after a strong run = crowded longs = fragile momentum; (3) cross-sectional mean premium = market-wide leverage factor; (4) spreads must be scaled up in stress, not a constant snapshot.
- SKIP: the arbitrage itself (no spot leg). (Part 3 = proofs and robustness appendix; not read line by line.)

## 2209.05559 — DRL for Crypto Trading: Addressing Backtest Overfitting (Gort et al. 2022)
- 10 coins, 5-min bars, PPO/TD3/SAC, long-only, 0.3% fee. Features pruned by |corr| > 0.6 (kept volume, RSI, DX, ULTOSC, OBV, HT). Risk switch: liquidate everything when crypto-VIX (CVIX) > 90.
- Combinatorial CV: N = 5 groups, k = 2 validation -> 10 splits; H = 50 hyperparameter trials. PBO: matrix M (T' x H) of returns -> split rows into S blocks -> for each IS/OOS combination take the IS-best trial, its OOS relative rank w, logit ln(w/(1-w)); PBO = P(logit < 0). Reject if PBO > 10%.
- Walk-forward-selected PPO PBO 17.5% (rejected), SAC 21.3% (rejected), CPCV PPO 8.0%, TD3 9.6%. Test window only 2 months.
- USE: PBO gate at 10% (ours was 0.43 -> rejected by this paper's rule); pick hyperparameters by mean over combinatorial splits, not one validation window; market-wide volatility kill switch.

## 2601.20336 — Whitepaper claims vs market structure (Farzulla 2026)
- Zero-shot NLI topic profiles of 43 whitepapers vs 7 market statistics; Procrustes congruence 0.280 vs permutation-null mean 0.284 (p = 0.51). A non-detection.
- USE (method only): always report a statistic next to its own permutation-null mean — fitted statistics are positive under pure noise; base-token volume is not comparable across coins (use USD notional); effective rank of 7 market stats is only ~3.
- SKIP: no tradable signal.

## 2509.09751 — Meta-RL-Crypto (Wang et al. 2026)
- One LLM (Llama-7B) as actor / judge / meta-judge; multi-objective reward vector (net return, incremental Sharpe, drawdown penalty, liquidity/slippage, sentiment alignment), Elo aggregation with K scaled by volatility, DPO-style preference loss.
- Evidence is weak: BTC/ETH/SOL, ~1-month windows per regime, bear-regime return -8%, Sharpe 0.05-0.30, and the "bearish"/"bullish" labels contradict the listed prices.
- USE (idea only): learn from each trade with a *vector* reward (P&L, risk contribution, drawdown, cost) rather than a single score — applicable to the online learner's trust update. SKIP the LLM machinery.

## 2512.08124 — Long-only portfolio by ranking assets, NN (Yang 2025)
- 10 large caps, daily, May 2020-Nov 2023. MLP (20,20) refit every 10 days on an 80-day window; features: last return, volatility, Sharpe, return-rank correlation (trend strength). Target = cross-sectional rank of next-day return raised to power n; weights = normalised prediction; smoothing w~_t = (0.7*w~_{t-1} + w^_t)/1.7.
- rank^2 target best: Sharpe 1.01, IR vs equal-weight 0.94 (rank^1 0.22, raw return 0.01, rank^4 -0.08). All Sharpe values 0.79-1.01 against equal-weight 0.86: the edge over the benchmark is small and one seed (seed = 10).
- "Follow the loser" (mean-reversion portfolios: PAMR, OLMAR, CWMR, RMR) lose badly in crypto (Sharpe -0.2..0.07, max DD 96%) because losers keep falling. Follow-the-winner ~ benchmark.
- USE: convex transform of the rank target (rank^2) puts weight on the top of the cross-section -> a cheap step from median-oriented to mean/tail-oriented learning; weight-decay smoothing to cut turnover. Confirms our own finding that reversal loses and losers keep falling.

## 1811.07860 — Cryptoasset Factor Models (Kakushadze 2018)
- Daily open-to-close log returns, Fama-MacBeth cross-sectional regressions on out-of-sample loadings: intercept, cap = ln(market cap), mom = previous day's return, hlv = 0.5*ln(mean over d days of ((H-L)/C)^2), vol = ln(mean dollar volume). Annualised t-stat = sqrt(365)*mean/sd of daily factor returns.
- mom dominates with a NEGATIVE coefficient: strong 1-day cross-sectional mean reversion; the day before (mom1) also negative; beyond that mixed. cap and hlv add value; volume does not (except maybe previous day's). Universe 66-362 coins, 2015-2018, no costs, daily close-to-close on CoinMarketCap composite prices (bid-ask bounce and stale prices inflate 1-day reversal).
- USE: residualise against {intercept, size proxy, hlv, short-term reversal} before measuring momentum — 7-day momentum should skip the most recent day(s) because the 1-2 day component is reversal. Log-vol (not vol) as a loading.
- CAUTION: our own test of 24h reversal through the optimiser lost heavily (Sharpe -1.7) on executable perp prices; the paper's effect is probably microstructure, not tradable.

## 2601.07664 — Crypto Pricing with Hidden Factors (Brigida 2026)
- Weekly, 253 coins ever in the top 100 (survivorship-free), Jan 2023-Dec 2024, Giglio-Xiu three-pass (PCA latent factors K = 7, map observed factors, cross-sectional prices of risk; block bootstrap b = 8).
- Crypto momentum (5-week formation, top/bottom 25%, value-weighted): mean +0.49%/wk, sd 7.4%, min -34.5% in one week, kurtosis 4.0; price of risk -0.087 (p = 0.89) -> **momentum was NOT a priced factor in 2023-24**, robust to 20/80, 25/75, 30/70 breakpoints.
- Size (small minus big) is the robust one: +0.43%/wk (p = 0.008), ~22%/yr, but vanishes with a $500m cap screen (lives in small caps). Crypto market premium ~24.5%/yr. Software-stock and equity-market exposure priced (suggestive). Fear/Greed innovations: negative price of risk (p = 0.058).
- USE: (1) momentum's drawback list: unpriced in the latest academic sample, crash-prone (-34% week), so our +30% is plausibly regime luck; (2) control for latent PCA factors (K ~ 5-7) not just one market beta when forming residual momentum; (3) the crypto market factor and a size proxy as conditioning states.

## 2108.11921 — A Time-Varying Network for Cryptocurrencies (Guo, Haerdle, Tao 2021)  [part 1 of 2 read here]
- 182 coins, daily, 2016-2018. Directed network: adaptive-Lasso regression of each coin's standardised return on all others' lagged returns in a 360-day rolling window -> adjacency A_t (i -> j means i predicts j). Regularised Laplacian L = D_R^-1/2 A D_C^-1/2 (tau = mean degree).
- Similarity S_t = L_t + alpha_t * X W_t X' where X = technology dummies (hash algorithm, proof type), W = adoption-rate weights. Smooth S_t over past periods only with a discrete boundary kernel (no look-ahead), SVD, row-normalise top-K singular vectors, spherical k-medians -> K = 4 communities, time-varying membership.
- Within-community future return correlation is higher than cross-community (0.37 vs 0.34 at 7 days; t ~ 8-11): communities carry real co-movement information; return-only clustering (DI-SIM) does not.
- Trading signal: for each coin, average return of the *other* coins in its community; long top quartile / short bottom quartile -> 1.08%/day gross, not reverting within a week (2016-18, no costs, small illiquid coins, daily close prices).
- USE: peer/community momentum as a feature (we already had a correlation-peer version); better: cluster on residual correlation with past-only kernel smoothing and use community-mean return minus own return. Also diversification constraint: cap exposure per community, not just per name.

## 2602.00776 — Explainable Patterns in Cryptocurrency Microstructure (Bieganowski, Slepaczuk 2026)
- Binance perps BTC, LTC, ETC, ENJ, ROSE; 1-second top-of-book + trades, 2022-01 to 2025-10; target 3-second mid log-return; CatBoost, walk-forward with purge gap, Optuna in inner CV; trained on MSE, *selected* by GMADL = -(sigmoid(a*R*Rhat) - 1/2)*|R|^b.
- Same features matter on every coin (Spearman of SHAP rankings high): L1 order-book imbalance >> net order flow, VWAP-buy/sell-to-mid, spread, volatility, n trades. Imbalance effect monotone and concave; stronger for large relative tick size (imbalance = position of efficient price inside the spread; corr 0.94 with a finer-tick proxy).
- Taker backtest (cross the spread, fees): significant vs buy-and-hold only for ETC, ENJ, ROSE (p < 0.05); BTC and LTC not. Maker version: none significant, and wiped out in the 10 Oct 2025 crash by adverse selection while the taker short made money. Holding time 1-2 s; latency not modelled, so results are an upper bound.
- USE: (1) scale-free relative features transfer across coins -> pooled cross-sectional model is justified; (2) deactivate/shrink signals when spreads are wide (wide spread = low confidence + high adverse selection) -> a meter input; (3) extreme-prediction magnitude itself flags a crash regime; (4) do not rely on passive fills in stress.
- SKIP: 3-second signals need L1 book data we do not have (we only have OHLCV; our CLV signed-volume proxy is the nearest substitute).

## 2108.11921 (part 2) — momentum spillover results
- Community-peer momentum decile table: next-day winner-minus-loser 1.08% (t = 12.2); days 2-7 after formation are ~0 (0.05, 0.12, 0.14, -0.13, 0.16, -0.09): **the whole effect is in the first day** and "does not revert" only means it is not given back. It survives splits by volatility index (1.30% low vs 0.98% high VCRIX), TED spread, attention and policy uncertainty.
- USE: peer momentum is a 1-day lead-lag effect -> must be a fast feature (last 4-24h of peers' return), not a multi-day one. Slightly stronger in low-volatility states.

## 2607.09230 — When Does Order Flow Matter? L2 liquidity-state transitions (Jeon 2026)
- Binance BTC/ETH perps 2023-2026, top-20 book per minute; target = post-event liquidity state {calm, mixed, stressed} from terciles (train-fold only) of relative spread, top-20 depth, |imbalance|; 40 rolling monthly OOS folds, event-clustered bootstrap, blocked permutation nulls (shuffle only the features under test within month x symbol x state blocks).
- Staged admission: marginal -> coarse pre-state (+0.034/+0.045 joint NLL+Brier gain) -> continuous-feature multinomial/ordered **logit is WORSE than the coarse state** (-0.048/-0.034) -> shallow gradient boosting (depth 3, 60 iterations, lr 0.05, L2 = 1) on the same features +0.044/+0.060 -> order flow on top +0.010 pooled, but only ETH (and 5-10x larger in stressed states); BTC not established.
- The gain is in *calibration of state probabilities*, not accuracy (0.586 vs base rate 0.571).
- USE — this is the blueprint for the probability meter: (1) "state-first": the pre-trade liquidity/volatility state is the first-order predictor, model layers are admitted only if they beat the layer below out-of-sample and against a shuffle null; (2) use a shallow, heavily regularised GBM (depth 3, ~60 trees) rather than a linear/logit map from features to probability; (3) score the meter by log-loss and Brier (proper scores), not accuracy; (4) signals matter more in stressed states for some assets -> allow state x signal interactions; (5) per-asset reporting, never pooled only.

## 2506.05764 — LOB microstructure: better inputs matter more than another hidden layer (Wang 2025)
- Bybit BTC/USDT, 100 ms snapshots, one day (2025-01-30). Logistic regression, XGBoost, CatBoost, CNN+LSTM (bidirectional LSTM-32), CNN+XGBoost, DeepLOB. Binary and ternary labels at 100 ms / 500 ms / 1 s.
- With Savitzky-Golay smoothing (cubic, 21-point window) every model improves and XGBoost / logistic regression match or beat the deep nets by 1-2% (binary 500 ms: XGB 0.728, logit 0.728, DeepLOB 0.719). Kalman smoothing (untuned) hurts. Using 10 stacked snapshots instead of 1 adds ~2% accuracy.
- CAUTION: the SG filter as written is a centred window (uses t+1..t+10) -> look-ahead in the inputs; one day of data. Evidence is weak.
- USE: denoise inputs before modelling but only with causal filters; ternary label with a "flat" band sized to give balanced classes; simple models first. Supports making the meter a GBM, not another deep net.

## 2011.03741 — Predictability of cryptocurrencies via Bayesian Hidden Markov Models (Koki, Leonardos, Piliouras 2020)
- Daily BTC/ETH/XRP 2014-2019. Normal-emission HMMs with 2-5 states; homogeneous (HHM) vs non-homogeneous (NHHM: transition probabilities p_ij(t) = softmax(x_t * beta_ij), a multinomial-logit function of predictors, Polya-Gamma Gibbs sampling, forward-backward state draws). Predictors: FX, gold, oil, S&P 500, VIX, 10y yield, hash rate, block size, AR(1). Scored by CRPS and MSE of one-step predictive densities.
- 4-state NHHM best for all three coins (avg CRPS BTC 1.78 vs RW 1.98; ETH 1.56 vs 2.15; XRP 1.39 vs 2.21); 5 states worse. All HMMs beat single-regime RW / kitchen sink / AR(5).
- BTC states: 1 bear (mean -0.46%/day, sd 5.9, 35% of time), 2 and 3 bull (+0.49 / +0.47, sd 2.5 / 1.7), 4 calm (0.02, sd 0.53). States are NOT persistent — frequent alternation. VIX and Treasury yield drive transition probabilities for all three coins (inclusion prob ~1.0 and 0.5-0.9); most predictors insignificant in the mean equation.
- Only 30 out-of-sample days: weak evidence.
- USE: upgrade our 3-state homogeneous HMM to 4 states with covariate-driven transition probabilities (drivers available to us: market-wide realised vol, cross-sectional mean funding, BTC trend); use the *predictive density* (not a point forecast) -> P(return > cost) is exactly a meter input; score with CRPS.

## 1912.03270 — BitMEX funding rate correlation with Bitcoin exchange rate (Nimmagadda, Sasanka 2019)
- 8-hour funding and price, Jun 2016-Oct 2019 (3,649 obs). Funding changes show ARCH effects (alpha1 = 0.284); EGARCH(1,1) fits best (alpha 0.129, gamma 0.413, beta 0.547). Granger causality runs both ways between differenced funding and differenced price (F = 7.1 funding -> price; 4.3 price -> funding).
- No trading test, no sign or size of the effect reported.
- USE: funding *changes* and funding *volatility* (EGARCH-style) as state features; lagged funding as a predictor is justified but direction must be learned from data (our own test: negative-funding coins kept falling).

## 1909.10957 — A Peek into the Unobservable: hidden states for BTC and ETH (Koki, Leonardos, Piliouras 2019/2021)
- Earlier 2-state version of 2011.03741: NHHM with logistic time-varying transitions (Polya-Gamma). BTC 2014-2019: state 1 = high vol / higher return (~1/3 of days; kurtosis 7.9), state 2 = low vol, long memory (kurtosis 45: rare huge jumps inside the "calm" state). Same states recovered on 2017-2019. For ETH the smoothed state probabilities hover near 0.5: no well-defined regime.
- Authors themselves suggest a third state and a "grey zone" for probabilities near 0.5.
- USE: (1) a regime label is only usable when its probability is far from 0.5 -> the meter should scale leverage by regime *confidence* (|p - 0.5|), and treat the grey zone as low-leverage; (2) the calm state hides fat tails -> never lever up on "calm" alone.

## 2411.07585 — RL Framework for Quantitative Trading (Yasin, Gill 2024)
- AAPL daily, 2 years, DQN / PPO / A2C with 20 TA-Lib indicators, in-sample only. PPO: 101 trades, 27% win rate, negative. DQN "best" at lr = 1e-2 made a single trade (i.e. buy-and-hold) — an overfit artefact they acknowledge.
- Useful observations only: immediate per-step reward makes agents chase tiny gains; a terminal-only reward gives no credit assignment; many momentum oscillators (RSI, MOM, STOCH, MACD, CCI, ROC, CMO, UO) are mutually highly correlated -> redundant inputs.
- SKIP as evidence. USE: prune correlated indicator families before feeding any learner.

## 2307.01599 — CryptoRLPM: RL portfolio management with on-chain data (Huang, Tanaka 2023)
- Per-coin "crypto module" (DQN choosing 0% or 100% in the coin vs cash), votes averaged across coins. On-chain metrics chosen per coin: Pearson correlation with 12/24/48-day returns, top/bottom 5 per horizon, top-10 by frequency, then rolling PCA keeping 80% variance. Backtest Mar-Sep 2022 on 4 coins: +31% to +80% while coins fell 38-56% (i.e. mostly being in cash in a bear market). One period, no costs stated, feature selection window unclear.
- USE: per-asset on/off (cash) gating is what generated the result -> supports a meter that can go to zero exposure; rolling PCA to compress correlated state features. SKIP on-chain data (not available for most Delta perps).

## 2109.14789 — Bitcoin strategy via deep RL: LSTM + PPO (Liu et al. 2021)
- Hourly BTC Aug 2017-Feb 2021, differenced + min-max scaled, 70/10/20 split. Price-fit MSE: LSTM 0.0015 < Transformer 0.0044 < SVM 0.0084 < TCN 0.0133 < MLP 0.0251 (window 10, 4 LSTM layers, 50 units, dropout 0.2). PPO agent with an LSTM policy, reward = Omega ratio; fee 0.25%.
- Test result +341% vs buy-and-hold +302% in a straight bull run: the agent is essentially long. One split, one asset.
- USE: Omega ratio (sum of gains above a threshold / sum of losses below it) as a reward or meter statistic — it uses the whole return distribution, not just mean and variance. SKIP the performance claim.

## 2505.07660 — DRL comparison on BTC and XRP (Fangnon et al. 2025)
- Daily data, DQN / Double DQN / Dueling DQN / A2C; state = 60 days of normalised price, vol-scaled returns at 1/2/3/12 months (r / (sigma * sqrt(h)) with EWM sigma), MACD normalised by rolling std, RSI-30. Reward r_t*A_t - C*|A_t - A_{t-1}|, terminal penalty if 70% of capital lost. Results are equity plots only, no statistics; BTC agents mostly lose.
- USE: volatility-scaled multi-horizon returns as momentum inputs (standard time-series-momentum normalisation). SKIP results.

## 2508.02356 — Multi-timeframe neural trading system (Zhang Wei 2025)
- Two-stage design: (1) small "trend networks" give a -1..+1 regime score from BTC dominance, network activity, multi-timeframe moving averages; (2) regime-specific "direction networks": three CNN heads (minute / hour / day) + order-book statistics + sentiment, combined by soft attention (alpha_i = softmax(f(x_i, h))), 3-class output, ~520k parameters; ensemble vote with confidence -> large / small / no position.
- Reported profit factor only 1.15 (CNN+attention) vs 1.08 (LSTM) vs 0.98 (CNN, no attention) vs 0.95 (LSTM, no attention); no Sharpe, dates or sample sizes. Production notes: data gaps and latency mattered more than model accuracy.
- USE: the architecture pattern is the meter in miniature — regime score selects the model, confidence x cross-model agreement sets position size in tiers, abstain below a threshold. Attention over timeframe heads is cheap to add to our RNN. Note CNN beat LSTM here too.

## 2412.18202 — Autoencoder-CNN-GAN trading strategy (Hu et al. 2024)
- BTC perp; denoising autoencoder -> 1-D CNN + pooling -> GAN features (160-d) -> dense classifier of the direction of *large* moves; hold 10 bars or stop-loss. Claims 61.2% accuracy and net value 1 -> 1,370,000 described as "120% return", Sharpe 2.5; dates and bar sizes are inconsistent within the paper (10-min vs 5-min bars; test from 2024 vs backtest from 2019).
- Not credible as evidence. USE (idea only): train on windows that precede large moves; fixed-horizon exit plus stop-loss.

## 2511.13239 — Talyxion: risk-managed crypto portfolio allocation (Nguyen 2025)
- Pipeline: liquid top-cap universe with a trend-shape filter (keep up-trending, drop sideways / persistently falling) -> rank by Sharpe and max drawdown -> weights w_i = 0.5 * inverse-vol share + 0.5 * Sharpe share, daily rebalance -> drawdown ladder: cut exposure 20% at -2% drawdown, 40% at -4%, flat at -6%, one-day cool-off before re-entry (thresholds tuned with Optuna; 1%/3% churned, 5%/10% failed to contain losses).
- Backtest Jan 2023-Aug 2025 (7 assets incl. PAXG gold token): Sharpe 3.02, ROI 33.9%, max DD 7.8% vs buy-and-hold Sharpe 1.71, ROI 65%, DD 15%. Live 30 days: +16.7%, Sharpe 5.7 — one month, long-biased in a rising market; universe filter uses hindsight on "trend shape".
- USE: a drawdown-triggered de-leveraging ladder with a cool-off as the outermost layer of the meter (portfolio-level circuit breaker, independent of the signal); blend of inverse-vol and recent risk-adjusted performance for sizing. SKIP the headline Sharpe.

## 2511.00665 — Technical analysis meets ML: Bitcoin evidence (Islas Anguiano, Garcia-Medina 2025)
- Daily BTC, train 2021-01 to 2024-01, test 2024-04-14 to 2024-12-31 (~260 days). Inputs: 95-day window of binary up/down. LSTM accuracy 0.561 (averaged over 10 seeds), LightGBM 0.584 (AUC objective). Returns: LSTM +65% (+53% after 0.1% fees, 120 trades), LightGBM +53% (+40%, 136 trades), buy-and-hold +42.5%, MACD+ADX +35% (14 trades), EMA 6/95 cross +26% (8 trades). Only the LSTM beats buy-and-hold net; no significance test, one test period.
- USE: average neural predictions over ~10 seeds (we used one); ADX-style trend-strength gate improved a trend rule (MACD+ADX > EMA cross) -> trend *strength* is a natural meter input for momentum trades.

## 2508.16378 — Sentiment-aware mean-variance optimisation (Chen 2026)
- BTC, ETH, ADA, BNB, XRP daily 2020-2025. Per-asset rolling ridge (180-day window) of next-day return on [RSI14, 1(P > SMA14), news sentiment]; fitted value added to the historical mean -> long-only mean-variance (lambda = 2) with weight cap 0.4, turnover cap ||w_t - w_{t-1}||_1 <= 0.8, 0.1% cost.
- Sharpe: combined 0.71, technical-only 0.70, momentum 0.70, sentiment-only 0.60, equal-weight 0.58. Max drawdowns 82-89% for every variant (momentum 86%). Rolling coefficients: RSI ~ 0 always; SMA-trend coefficient cyclical (matters in clean trends, not in chop); sentiment coefficient flips sign in stress.
- USE: (1) a concrete momentum drawback: long-only momentum had an 86% drawdown in 2022 — signals gave no protection when correlations went to 1; (2) coefficient instability -> the meter must be re-estimated on a rolling basis and trend signals should be gated by a "clean trend vs chop" state; (3) an explicit turnover cap in the optimiser.

## 2412.14529 — Time-series categorisation + Temporal Fusion Transformers (Peik et al. 2024)
- 7-minute bars (1-minute judged too noisy from bid-ask bounce), 13 Binance pairs pooled; each 8-bar sub-series labelled by its up/down pattern (2^7 = 128 categories, or 64 without the last bar); one TFT per category (hidden 70, 4 LSTM layers, 4 heads); a Markov-chain "selector" predicts the next category (79% accurate) and routes to that model.
- Test = two weeks of LTC: accuracy 0.539 vs plain TFT 0.535 vs LSTM 0.496; +4% vs -2% hold, **zero fees assumed**. With a perfect selector +148% -> everything hinges on the regime selector. Not credible as trading evidence.
- USE: pool sub-series across coins to train regime-specific experts (data augmentation across the cross-section); "selector quality dominates" is the same lesson as our trust-weight failure. A cheap online-updatable Markov chain is a reasonable selector baseline.

## 2504.17079 — Hybrid attention Transformer + GRU for price prediction (Mahdi et al. 2025)
- Daily BTC / ETH price *levels* from lagged price, volume, Fear & Greed; Transformer encoder (positional encoding, multi-head self-attention, FFN, residual + LayerNorm) feeding a GRU decoder; min-max scaling; 80/20 split. MAPE 2.8% vs BiGRU 3.3% (BTC, difference not significant after Bonferroni) and vs BiLSTM 9.6%; RBFN / GRNN 9-16%.
- Level forecasts with one-step lag are dominated by persistence (a random walk gives ~2-3% daily MAPE), so these numbers say nothing about tradable edge; no trading test.
- USE: architecture only — attention encoder in front of a GRU is a cheap addition to our RNN; BiGRU was statistically as good as the hybrid and much better than BiLSTM on BTC. Fear & Greed as a market-state covariate.

## 2506.22055 — LSTM + XGBoost hybrid (Gautam 2025)
- LSTM (64-d final hidden state) as a feature extractor, XGBoost regressor on top; daily BTC/ETH/DOGE/LTC price levels. MAPE 4.9% (hybrid) vs XGBoost 5.3%, LSTM 5.7%, Transformer 5.9%, ARIMA 6.7%. No trading test, no dates for the split.
- USE: the stacking pattern — feed learned sequence embeddings (our RNN's hidden state / head outputs) into a boosted-tree model together with tabular state features. That is a natural way to build the meter on top of the existing online RNN.

## 2606.04574 — Dynamic multi-pair trading with deep RL at 10x leverage (Lebiedz, Slepaczuk 2026)  [all 3 parts]
- Binance USD-M perps, 1h bars, in-sample 2024, out-of-sample 2025. Monthly: top-100 by 2-month volume -> all 4,950 pairs scored 0.5*(1 - p_EngleGranger) + 0.5*R^2, hard filters Hurst < 0.5 and beta > 0 -> top 20 pairs, equal capital.
- "Fixed risk, adaptive mean": z = (pA - beta*pB - mu_t)/sigma; beta on a 1-month window, mu/sigma on 168h; on entry FREEZE beta and sigma, keep the mean live. Enter at |z| crossing 3.0, exit at 0, stop at 2x entry (|z| = 6), "SL lock" (no re-entry until z returns to 0), time-decay stop (stop tightens linearly from 50% to 100% of 168h). Signal on close, fill on next open. Fee 0.05%/side; funding, spread, impact NOT modelled.
- 10x leverage is applied per trade (margin x 10 = notional; liquidated when loss = margin). Baseline OOS 2025 at 10x: CAGR 30%, vol 62%, max DD 34%, Sharpe 0.49, win rate 60%, avg win +22.9% / avg loss -31.4% of margin (i.e. +2.3% / -3.1% unlevered), 616 trades, 55h holding.
- FRAGILITY: entry 2.5 -> CAGR -14%; 3.5 -> -25%; stop 1.5 -> -32%; z-window 120h -> -44%, 216h -> -15%; 30 pairs -> -19%; fee 0.10% -> -6%; no beta hedge -> -19%; SL lock off -> +2%; time-decay off -> -1%. Only the exact chosen parameters were profitable.
- RL overlay (PPO + LSTM-128, state = [z, position, time-in-position], reward = per-step PnL with losses x1.2, trained unlevered and unshielded, deployed behind the deterministic shield): seed 42 CAGR 199%, Sharpe 2.8; five seeds: -3%, 33%, 43%, 49%, 199% (mean 64%, sd 70%); bootstrap p = 0.06 vs baseline. Removing the shield: max DD 35% -> 65%, Sharpe 2.8 -> 0.85. Richer state (adding the baseline signal or Hurst) and sparse/guided rewards generalised WORSE. Fee 0.10%: CAGR 199% -> 63%.
- USE — the only paper that actually runs 10x, and the lessons are specific:
  1. 10x was only survivable because the underlying is a *hedged, low-vol spread* (unlevered loss per trade ~3%) with a hard stop and liquidation modelled; it is not applicable to outright alt positions.
  2. "Learned policy inside a deterministic shield": the learner chooses timing/size, fixed non-learned rules bound the loss (stop, re-entry lock, time stop). Train the learner WITHOUT the shield, deploy WITH it.
  3. Asymmetric reward (losses x1.2) and per-step (dense) reward worked best; minimal state beat rich state.
  4. Seed dispersion is huge -> ensemble/seed-average; one seed is not a result.
  5. Parameter plateaus, not peaks; expect most neighbouring parameter sets to lose.
  6. Leverage is invisible to the policy (state has no capital variables): decide direction first, set leverage separately — exactly the separation the meter needs.

## 2305.06961 — Copula-based trading of cointegrated crypto pairs (Tadi, Witzany 2023)
- 20 Binance USDT perps, hourly, Jan 2021-Jan 2023; 3-week formation / 1-week trading, 104 rolling cycles. Spreads vs BTC: S_i = BTC - beta_i*P_i; keep spreads stationary under Engle-Granger (ADF) or nonlinear KSS test (delta*S^3 term, critical value -1.92 at 10%); pick the two alts with highest Kendall tau with BTC, so the traded pair is alt-vs-alt with BTC cancelling. Fit marginals by AIC, then the best copula by AIC (Tawn type 1/2 and BB7 chosen most often, i.e. asymmetric tail dependence, Gaussian only ~5%).
- Signal: conditional probabilities h(1|2) = dC/du2, h(2|1); open when h(1|2) < a1 and h(2|1) > 1 - a1 (a1 = 0.10 best), close when both within 0.10 of 0.5. Taker fees 0.04%.
- Result (a1 = 0.10): annual return 37%, vol 38%, Sharpe 0.97, max DD -36%; looser thresholds are worse (Sharpe 0.56, 0.48). BTC buy-and-hold Sharpe -0.23. Only two alts traded per week; no funding; one 2-year period.
- USE: (1) a ready-made "probability of mispricing" in [0,1] from a copula conditional CDF — a principled input for a probability meter; (2) crypto dependence is asymmetric in the tails -> tail-dependence-aware risk, not Gaussian correlation; (3) tighter (more extreme) entry thresholds had both higher return and lower vol.

## 2402.11930 — Stylized facts of high-frequency Bitcoin time series (Tang et al. 2025)
- BTC 10-minute data 2019-2022, two volatility regimes. Peak-of-PDF scaling P_max(t) ~ t^-H: H = 0.415 (2019-20) and 0.478 (2021-22) at short intervals -> anti-persistent / sub-diffusive; H = 0.61 and 0.65 at long intervals (hours to days) -> weakly super-diffusive (trending). Return ACF is negative at lags < ~20 min then oscillates around zero; |return| ACF decays as a power law (slope ~ -1.1), i.e. long-memory volatility.
- Tails: q-Gaussian with q ~ 1.5 (tail exponent ~4), equivalently a Student-t with nu = (3 - q)/(q - 1) = 3 degrees of freedom; PDFs collapse under rescaling by t^H (self-similar) after removing a 1-week moving-average trend. MF-DFA: multifractal, generalised Hurst h(w) falls from ~0.78 (w = -5) to ~0.36 (w = +5); h(2) = 0.46.
- USE: (1) the sign of serial dependence flips with horizon: reversal below ~1 hour, persistence from several hours to days -> this is the mathematical reason 24h reversal failed and 7-day momentum worked in our tests; measure momentum over multi-day windows and skip the most recent hour(s); (2) model returns as Student-t(3), not Gaussian, when turning a forecast into P(profit) or a liquidation probability; (3) the scale-dependent Hurst H(tau) per coin is itself a regime feature (H_long - H_short).

## 2210.10971 — Optimal settings for cryptocurrency trading pairs (Zhang, Zhou 2024)
- Exchange-design problem: which trading pairs an exchange should list; rank-2 regularised eigen-decomposition of the volume matrix (a "gravity" vector w1 and an attraction/repulsion vector w2) + branch-and-bound search under a connectivity constraint.
- SKIP: not a trading strategy. Only take-away: traded volume concentrates in the top ~20 coins (78-95% of volume) -> restrict leverage to the liquid core.

## 2407.16103 — RL pair trading: a dynamic scaling approach (Yang, Malik 2024)
- BTC-EUR vs BTC-GBP on Binance, 1-minute bars; formation Oct-Nov 2023, test = December 2023 only. Rolling-window regression spread, z-score; grid search gives open 1.8, close 0.4, window 900. Fee 0.02%.
- RL1 chooses timing (discrete long-leg / short-leg / close); RL2 additionally chooses SIZE, action in [-1, 1] = fraction of capital, state = [position, spread z, zone], reward = realised P&L + small bonus for acting in the "right" zone - penalty on |position change|.
- One-month results: rule-based +8.3%; RL1 (A2C) +9.9%; RL2 (A2C, sizing) +31.5%; but PPO / DQN / SAC variants lost 32-87% -> outcome depends entirely on the algorithm/seed; at 0.05% fees RL2 falls to +7.4%. Profitable agents trade LESS and win bigger.
- USE: evidence (weak, one month) that letting the learner scale size with opportunity quality adds more than timing alone — the core premise of a leverage meter; penalise position changes inside the reward. CAUTION: the same setup with a different algorithm lost almost everything.

## 2405.15461 — Optimal market-neutral multivariate pair trading (Yang, Malik 2024)  [part 1; part 2 = conclusion + BTC/SOL appendix, same method]
- "Pairs" are ETH priced in USD / CAD / GBP / EUR on Kraken spot; trade the fiat-fiat spread through ETH without holding ETH. z-score thresholds found by grid search are extreme (open 9 sd, close 7 sd at 5 min). Capital allocation by a bi-objective convex programme: max sum W*(expected profit) - lambda * W' Cov W, subject to per-pair and per-currency weight limits and exact ETH-neutrality (with fees inside the constraint); expected profit = mean-reversion time x mean return.
- Full cycle (Jan 2021-Oct 2022), 0.1% fee: 15.5%/yr at lambda = 1, 37.7% at lambda = 0.5, 7.7% at lambda = 2 (Sharpe 0.68 / 1.11 / 0.44); zero fee triples it. Win/loss ratio only 1.1-1.2 over ~12,000 trades. Bear year 2022: 5%.
- SKIP for Delta (needs multi-fiat spot books). USE: (1) the risk-aversion parameter lambda is a *leverage dial*: halving lambda roughly doubled return and volatility — the meter can act through lambda / the vol budget rather than a separate leverage number; (2) put fees inside the neutrality constraint; (3) thresholds were tuned on a window overlapping the test -> discount the results.

## 2604.20949 — "Aliens on Earth": early detection of latent microstructure regimes (Hiremath, Hiremath 2026)  [both parts]
- Three-regime causal model: stable -> latent build-up (slow linear drift alpha*t in book features, below normal thresholds) -> stress. Theory: positive expected lead time iff drift-to-noise eta = alpha/sigma > sqrt(2*log(1/delta)/T1) (T1 = build-up length, delta = false-alarm level); P(detect before stress) >= 1 - exp(-eta^2*T1/2 + sqrt(2*T1*log(1/delta))) - delta; and a hard trade-off: coverage <= 1 - Phi(lead * eta / sqrt(T1)).
- Detector: four channels — (i) entropy of the *filtered* HMM state probabilities, (ii) depth erosion (relative decline, only if monotone over the window), (iii) spread drift, (iv) persistent order-flow imbalance; composite = MAX of channels; fire only on a RISING edge (S_t > threshold AND S_t > S_{t-1}) with a refractory period; threshold = running empirical percentile (85th).
- Simulation (200 runs): lead +18.6 steps, precision 1.00, coverage 0.54; imbalance and volatility detectors have NEGATIVE lead (-4, -7): they react to stress, they do not predict it. Ablations: no rising-edge -> precision 0.71; SUM instead of MAX -> coverage 0.38; no HMM entropy -> coverage 0.30. Real data: one week of BTC 1 Hz, 5 events (lead +38 s, 4/5 caught) — proof of concept only.
- USE: (1) HMM *entropy* (uncertainty about the regime), not just the regime probability, as a risk-off channel — consistent with the "grey zone" note from 1909.10957; (2) rising-edge + refractory logic for the meter's de-leveraging trigger so it fires at onset, not at the peak; (3) volatility and imbalance are lagging — a meter that only cuts leverage after vol has spiked is too late; liquidity erosion (falling volume/depth, widening range-based spread proxies) is the upstream signal available to us from OHLCV; (4) running-percentile thresholds instead of fixed levels; (5) the CUSUM condition tells us when early warning is impossible (short build-up, low SNR) — do not expect the meter to catch flash events.

## 1707.03746 — Bitcoin price with geometric fractional Brownian motion (Tarnopolski 2017)
- Daily BTC 2011-2017; Hurst by Haar-wavelet variance scaling: H = 0.557 +/- 0.073 (0.495 +/- 0.10 to end-2016), rolling H drifts between ~0.35 and 0.6. Monte Carlo of 10^4 geometric fBm paths X(t) = X0*exp(mu*t + sigma*B^H_t); forecast = median of the simulated terminal distribution; probabilities read off the empirical CDF.
- The H estimate's standard error (0.07-0.10) is as large as its distance from 0.5; author notes gfBm understates extreme moves.
- USE: (1) a forecast should be a *distribution* from which P(X > level) is read (the meter's P(profit)); with H > 0.5 the h-step variance scales as h^(2H), not h -> holding-period risk for trending coins is larger than sqrt-time; (2) treat rolling Hurst as a noisy state feature (wide error bars), never as a hard filter.

## 2406.19401 — Market risk factors for Bitcoin (Singh 2024)
- Weekly BTC excess returns on equity Fama-French factors + momentum, 2014-2024. R^2 = 0.005 on weekly returns (nothing significant); R^2 climbs to 0.35 only for 52-week moving averages (overlapping smoothed data -> inflated significance, autocorrelated residuals).
- USE: equity factors do not explain weekly crypto returns -> no need for equity-factor hedges at our horizon. SKIP otherwise.

## 2010.01241 — Deep learning for digital asset limit order books (Jha et al. 2020)
- Coinbase BTC, 100 ms snapshots, 9 days; temporal CNN (causal dilated convolutions, kernel 2, 6 dilation levels) on the top 10 levels; 3-class label from 2-second averaged mid moves; walk-forward 71% accuracy (61% down / 66% up recall, precision only 0.40-0.42 on the move classes after down-sampling the "stable" class). Nothing useful beyond 10 levels; longer training windows (7 days) kept improving; predictability persists up to ~1 minute; no P&L.
- USE: causal TCN is the right sequence block (again TCN chosen over LSTM/GRU for speed and stability); a "stable/no-move" class is easy and valuable -> the meter should predict "is a tradable move coming at all" before direction. SKIP: needs LOB data.

## 2010.08900 — Portfolio optimisation with MNTS processes and Foster-Hart risk (Kurosaki, Kim 2020)
- BTC, ETH, LTC, XRP daily 2015-2020; ARMA(1,1)-GARCH(1,1) per coin, standardised residuals modelled jointly as multivariate normal tempered stable (MNTS) vs normal vs Student-t; 500-day rolling window, 1,175 one-day-ahead forecasts. Normal residuals are rejected almost always (KS / Anderson-Darling); MNTS passes 99% VaR (Christoffersen) and AVaR (Berkowitz, Acerbi-Szekely) backtests in all sub-periods, Student-t fails in two.
- Foster-Hart risk R(g): the unique positive root of E[ log(1 + g/R) ] = 0 for a gamble g with E[g] > 0 and P(g < 0) > 0 = the minimum wealth per unit of exposure below which repeated betting leads to ruin with certainty. Mean-FH optimisation gave the highest cumulative return and return/risk of the three objectives (SD, AVaR, FH), with and without costs.
- USE — the mathematical core of the leverage meter:
  * For a trade with predictive return distribution g (per unit notional, net of costs and funding), the bankruptcy-proof leverage is L_FH = 1 / R(g). If E[g] <= 0 there is no admissible leverage (do not trade). L_FH is where the expected log-growth E[log(1 + L*g)] crosses zero; the growth-optimal (Kelly) leverage L* = argmax E[log(1 + L*g)] lies below it (about half of L_FH for small edges). So: leverage = min(10, c * L*, L_FH, L_GEV-liquidation) with c <= 0.5 (fractional Kelly).
  * Both L* and L_FH are computed from the whole simulated distribution (fat tails included), so a small edge with a fat left tail automatically gets tiny leverage — exactly "reduce leverage by huge amounts when the probability is low".
  * Use GARCH-filtered, fat-tailed (tempered-stable or Student-t) scenarios, never Gaussian, and backtest the tail forecast with VaR/AVaR tests.

## 2605.06405 — Funding-aware optimal market making for perpetual DEXs (Le 2026)
- Avellaneda-Stoikov market making with funding as a stochastic state: cash dX = spread capture - q*f*dt, f = S*F (cash-scaled funding), df = kappa*(fbar - f)dt + sigma_f dW (OU). Value ansatz v = x + q*s + theta(t, q, f); reduced HJB 0 = d_t theta + kappa(fbar - f) d_f theta + 0.5 sigma_f^2 d_ff theta - q*f - phi*q^2 + ask/bid Hamiltonians with fill intensity Lambda*exp(-k*delta); optimal offsets delta* = 1/k - [theta(q -/+ dq) - theta(q)]; solved with a monotone upwind finite-difference scheme under a CFL condition.
- Calibration (Hyperliquid hourly funding): OU half-life 5.6 h (ETH), 4.1 h (BTC), 2.3 h (SOL); OU + jump fits far better (jump probability 0.2-2% per hour); funding-price innovation correlation ~0 (0.003, 0.028, -0.015).
- Result (100 seeds, proxy fills, 5-week holdout): small mean gain vs plain AS on ETH/BTC with ~36% lower inventory RMS; on SOL the "gain" was just more inventory risk; loses in high-funding and high-volatility windows.
- USE: (1) funding mean-reverts within hours -> a funding reading is informative for only the next few hours; expected funding cost over a 24h hold should be the OU-decayed forecast fbar + (f - fbar)*(1 - e^(-kappa*h))/(kappa*h), not the current rate held flat; (2) funding innovations are uncorrelated with price innovations -> funding is a *cost/carry* term, not a directional signal (agrees with our failed carry-alpha test); (3) the -q*f term belongs inside the position value: net expected return = alpha - sign(q)*E[funding] - costs, before any leverage decision; (4) funding has jumps -> stress the carry assumption. SKIP the market-making itself (needs maker fills and book data).

## 2510.22206 — Market-simulation-based RL for execution optimisation (Olby et al. 2025)
- Agent-based LOB simulator (Chiarella-type fundamental / momentum / noise agents, calibrated to Hang Seng futures, impact f(Q) = lambda*Q^gamma with gamma ~0.71); slippage = market risk + market impact, separated by counterfactual runs with the same seed. REINFORCE bandit learns the mean/sd of a (bi-)modal execution-time distribution; compared against the Almgren-Chriss efficient frontier min E(x) + lambda*V(x). RL schedules beat TWAP/VWAP mainly by cutting timing risk; trained on one day, tested on the next.
- SKIP for our size (orders of a few hundred rupees have no impact). USE: concave impact exponent ~0.7 if capacity is ever estimated; the frontier idea — judge any variant on a cost-vs-risk frontier rather than a single number.

## 2506.08573 — Designing funding rates for perpetual futures (Kim, Park 2025)  [main body sections 1-5 read; appendices are BSDE existence/uniqueness proofs]
- Exchange-side theory. Perp price Y solves an infinite-horizon BSDE; with funding functional Phi(s, X, Y) = H(phi(X), Y) - L phi + r*Y (H(y1,y2) = l*(y1 - y2) the "premium" term, L the generator), the unique admissible price is Y = phi(X) provided the anchoring strength l is large enough (l > inf_K (K + 0.5*(Cr/sqrt(2K) + M*C3)^2)*rho; with l too small prices are non-unique, e.g. 2*X also solves it). Practical 8-hour *averaged* funding (delta = 1/1095 yr) gives a price within O(sqrt(delta)) of the ideal one.
- For a perp on a power X^2 the funding must include -sigma^2 X^2: convexity is paid through funding.
- USE: (1) conceptual: the premium term H is zero in equilibrium yet pins the price — funding only "bites" when the perp is off its anchor, i.e. funding is a symptom of positioning pressure, not a return source; (2) funding paid at t reflects the previous 8 hours' average premium -> it is a lagged, smoothed state variable (consistent with the hours-long OU half-life in 2605.06405). SKIP the rest.

## 2512.01112 — Autodeleveraging: impossibilities and optimization (Chitra 2026)  [103 pages; introduction, results overview and model set-up read in full; theorem proofs and appendices not read line by line]
- ADL = last-resort loss socialisation when liquidations cannot be executed profitably: the exchange closes *winning* opposite positions. >95% of perp volume is on venues using the BitMEX queue: winners are ranked by profit x leverage and closed from the top. Results: (1) trilemma — no ADL rule gives solvency, exchange revenue and fairness together; the top winner's retained profit share decays to zero as the venue grows; (2) pro-rata is the unique fair rule, queue rules can wipe the top winner while leaving a near-identical account untouched; (3) ADL events cluster (Stackelberg / multi-round).
- 10 Oct 2025: Hyperliquid ADL closed ~$2.1bn in 12 minutes (40+ ADL waves in 10 minutes, 34,983 executions, 19,337 wallets, 162 tickers); loser deficit ~$100m, winners over-haircut by ~$45-52m. Earlier ADL episodes: Mar 2020, May 2021.
- Mechanics reminder: a 10x long is liquidated at roughly -9%; a 12% gap between price updates leaves negative equity (the loss beyond margin is what triggers ADL).
- USE for the leverage meter: (1) *leverage itself raises your ADL priority* — a profitable 10x short in a crash is first in the queue to be forcibly closed, so the hedge leg of a market-neutral book can vanish exactly when it is needed -> size as if shorts can be removed in a crash (cap leverage on both legs, do not rely on perfect neutrality); (2) liquidation distance must cover gap risk, not just continuous moves: required margin = GEV move + gap allowance; (3) crash days are when ADL, 10x wider spreads and funding jumps coincide -> the meter's stress state must cut leverage *before* (see 2604.20949), because after the event exits are not guaranteed; (4) prefer lower leverage with more names over high leverage in few names.

## 1909.04903 — Modelling Bitcoin returns volatility with GARCH models (Gyamerah 2019)
- Daily BTC 2014-2019 (2,054 days). sGARCH / iGARCH / threshold-GARCH(1,1) with Student-t, GED and normal-inverse-Gaussian (NIG) errors, ranked by AIC/BIC. Best: tGARCH(1,1)-NIG. Estimates: alpha ~0.19-0.23, beta ~0.80-0.83 (alpha + beta ~ 1: near-integrated, shocks to variance are very persistent); Student-t degrees of freedom ~2.5-3.2; NIG skew parameter negative; the leverage (asymmetry) coefficient is statistically zero (-0.005 +/- 0.06).
- In-sample fit only, no forecast test.
- USE: volatility model for the meter = GARCH(1,1)-type with fat-tailed, slightly skewed innovations (t with ~3 d.f., matching q = 1.5 from 2402.11930); variance is near-integrated -> EWMA is a fair approximation; no leverage effect in crypto -> do not assume vol rises more after falls than after rises (up-moves are just as dangerous for shorts).

## 2010.07402 — A horserace of volatility models for cryptocurrency (Chi, Hao 2020)  [sections 1-2 read in full; results taken from abstract/introduction; option-strategy tables not read line by line]
- BTC minute data (Binance spot 2017-2020, Deribit perp and options 2018-2020). HIST, EMA, ARCH, GARCH(1,1), EGARCH compared in-sample and out-of-sample: GARCH and EGARCH clearly best; EGARCH asymmetry term positive and insignificant (no leverage effect). Option-implied vol adds little to the GARCH forecast of realised vol; selling/buying the GARCH-vs-implied spread with delta hedging was profitable in their sample.
- USE: GARCH(1,1) as the volatility forecaster inside the meter; again no asymmetry. SKIP the options strategy (Delta India perp-only universe).

---
NOTE ON DEPTH from here on: the papers below are volatility/econometrics, options and forecasting papers. For each I read the abstract, introduction, method set-up and stated results (the first ~15-20k characters); long derivations, robustness tables and appendices were not read line by line. Papers above this line were read in full unless a note says otherwise.
---

## 2004.11674 — Skewed non-Gaussian GARCH for crypto volatility (Cerqueti, Giacalone, Mattera 2020)
- BTC, ETH, LTC daily; GARCH-family models with Normal, Student-t, GED and their skewed versions, ranked on out-of-sample volatility-forecast losses. Skewed GED best for BTC and LTC, skewed-t for ETH; relaxing normality and adding skew always improves forecasts.
- USE: skewed fat-tailed innovations for the predictive distribution -> long and short sides of a trade have different tail risk; fit the skew per coin.

## 2507.00575 — Pathwise roughness of Bitcoin realised volatility (Pontiggia 2026)
- BTC 1-minute data 2017-2024; realised-vol paths at 1/5/10/15-minute sampling; model-free normalised p-variation estimator (Cont-Das). Roughness index H of realised vol: medians 0.054, 0.065, 0.086, 0.080 — far below 0.5, i.e. volatility is "rough" (very jagged at short scales). Estimate exists in ~90% of 90-day windows but varies with period, sampling and jump treatment; realised vol can look rough even if true spot vol is not.
- USE: volatility is persistent in level but extremely noisy at short horizons -> smooth realised vol (multi-scale averages, HAR-style: 1h / 1d / 1w) before using it as a meter input; do not react to single-bar vol spikes. Rough-vol option models: SKIP.

## 2211.08281 — Forecasting Bitcoin volatility spikes with a Synthesizer Transformer (Herremans, Low 2022)
- Daily BTC 2018-2021; inputs: CryptoQuant on-chain/exchange data (flows, miner data, open interest, liquidations) and whale-alert tweets; target = next-day extreme-volatility spike; Synthesizer attention (learned attention weights without token-token dot products). Beats GARCH and other baselines for spike prediction; scaling positions by predicted volatility raised Sharpe and cut drawdown for buy-and-hold, mean-reversion and momentum rules.
- USE: predicting *volatility spikes* is easier and more useful than predicting direction; position scaling by predicted vol improved every base strategy -> core design principle of the meter (leverage ~ 1/forecast vol, cut on predicted spikes). Open interest and liquidation data would be valuable inputs if Delta's API exposes them (open interest is in the ticker feed).

## 2307.06400 — Quantile and expectile copula-based hidden Markov regression (Foroni, Merlo, Petrella 2023)
- Five coins (BTC, ETH, XRP, LTC, BCH), daily Jul 2017-Dec 2022, regressed on S&P 500, US Treasuries, dollar index, oil, gold. Regression coefficients for a chosen quantile/expectile tau switch with a latent Markov chain; cross-coin dependence via state-specific elliptical copulas; EM estimation with asymmetric-Laplace / asymmetric-normal working likelihoods. Finding: clear calm vs turbulent regimes; links to traditional assets are strongest in the *tails* of crypto returns.
- USE: model tail quantiles/expectiles directly (not mean + sigma) and let them depend on regime -> the meter can use a regime-conditional expected shortfall for the long and for the short side as its risk denominator; cross-coin dependence rises in the turbulent state (diversification disappears when it is needed).

## 2101.01261 — Hedging with Bitcoin futures: liquidation loss aversion and aggressive trading (Alexander, Deng, Zou 2021)  [sections 1-2 read in full; the optimal-hedge derivation and results tables in parts 2-3 not read line by line]
- Minute data, BTC perps on Binance/BitMEX/Bybit/Deribit/OKEx. Hedger minimises variance AND probability of forced liquidation; solution uses extreme-value theory on spot/futures extremes; tighter margin or more loss aversion -> smaller position.
- **Historical liquidation probability, BTC perp (Bybit, Jul 2020-May 2021, 1% maintenance margin), by leverage and holding time:**
  | Leverage | 8h | 1d | 5d | 15d | 30d |
  |---|---|---|---|---|---|
  | Long 5x | 0.09% | 0.55% | 5.9% | 11.6% | 14.0% |
  | Long 20x | 9.7% | 22.7% | 44.3% | 55.4% | 57.3% |
  | Long 50x | 46.8% | 62.5% | 78.1% | 82.8% | 83.0% |
  | Short 5x | 0.03% | 0.42% | 10.2% | 40.2% | 63.2% |
  | Short 20x | 8.9% | 25.3% | 62.6% | 84.0% | 93.9% |
  | Short 50x | 51.0% | 71.4% | 89.7% | 96.5% | 98.2% |
  (bull-market sample, so shorts fare worse). "Ignoring liquidations is almost suicidal."
- No margin calls on these venues: liquidation is automatic; on 19 May 2021 $8.6bn was liquidated and Binance futures was down ~3 hours (collateral could not be added). Fair-price marking barely reduces liquidations. Long liquidations are ~2-3x short liquidations by volume. Speculation index = volume / open interest.
- USE: (1) this is for BTC, the calmest coin — interpolating, 10x on BTC for a 1-day hold has roughly a 3-8% liquidation chance, and alts are 2-3x more volatile, so **10x is only defensible for holds of hours on the most liquid names, or on hedged spreads**; (2) liquidation probability grows fast with holding time -> leverage must fall with intended holding period (roughly L ~ 1/sqrt(horizon)); (3) exchange outages mean stops are not guaranteed -> keep spare margin (isolated margin per position, never rely on topping up); (4) volume/open-interest as a crowding/speculation feature if open interest is available.

## 2401.00507 — Portfolios with cryptocurrencies: Markowitz and GARCH-copula (Jeleskovic et al.)
- Traditional-asset, crypto-only and mixed portfolios; risk from GARCH marginals + (vine) copulas, weights from Markowitz. Mixed portfolio has the best Sharpe. USE: GARCH + copula for the joint scenario generator behind the meter (non-Gaussian dependence). Otherwise SKIP.

## 2410.15195 — Risk premia in the Bitcoin market (Almeida, Grith, Miftachov, Wang 2025)
- Deribit options + returns. BTC return premium ~66%/yr and variance risk premium ~14% (1-month horizon); Sharpe ~0.8. Unlike equities, 39% of the premium comes from large POSITIVE returns (+20% to +60% in a month); negative 1-3 sd returns account for only a third. Two regimes from clustering risk-neutral densities: in LOW-volatility regimes 52% of the premium is from large positive returns and the variance premium is higher.
- USE: crypto's expected return lives in the right tail -> (1) shorting is structurally expensive (you are short the upside jumps) — a concrete reason our short leg lost; (2) rank/median objectives throw away exactly the part of the distribution that pays; (3) in calm regimes upside-jump risk is highest -> do not lever shorts in calm markets.

## 2109.15110 — Deep Hawkes process for high-frequency market making (Kumar 2021)
- Simulated limit-order market; order arrivals modelled by a neural (LSTM + stacked denoising auto-encoder) Hawkes process with self/cross-excitation and book-state feedback; market-making agent beats a baseline in simulation. SKIP (simulation, needs order-level data). USE: self-excitation idea — large moves/liquidations cluster in time, so after one shock the conditional probability of another is elevated (keep leverage low for a refractory period).

## Final batch — 24 papers, ABSTRACT ONLY (not read in full; mostly outside what a perp-only 1h backtest can use)

| Paper | What it is | Use for us |
|---|---|---|
| 2307.09137 | EGARCH-DCC crypto/equity spillovers in COVID; Cornish-Fisher VaR | CF-VaR as a cheap fat-tail adjustment; otherwise skip |
| 2407.15766 | GARCH-EVT-copula VaR/ES/RVaR, BTC/LTC vs MSCI | confirms GARCH+EVT tails for margin (same idea as 2102.04591) |
| 2512.12815 | BTC–S&P correlation rose after spot ETF (DCC-GARCH, Chow) | skip (no equity data in our set) |
| 2403.03606 | Performer + BiLSTM price prediction, hourly/daily BTC/ETH/LTC | price-level forecasting, no trading test; skip |
| 2405.11431 | LSTM/CNN/Transformer comparison; ConvLSTM multivariate best | price-level RMSE only; skip |
| 1911.11819 | 1h-ahead up/down classifiers on technical indicators, SVM best, with backtest | supports classifier-on-indicators at 1h; pre-2020 data, fees light |
| 2512.22326 | TimeXer + global M2 for 70-day BTC forecasts | skip (macro, long horizon) |
| 2506.21246 | data-source diversity; on-chain features matter most | skip (no on-chain data) |
| 2504.13598 | NLP sentiment from blockchain-embedded text | skip |
| 2108.09750 | sub-second cross-exchange lead-lag, fee regime decides leader | skip (500 ms horizon; we have 1h/1m bars) |
| 2306.17178 | RL optimal execution with cross-exchange signals | skip (execution of large orders) |
| 2506.11813 | optimal execution HJB with regime-switching resilience | skip |
| 2009.11007 | SVCJ option pricing; price jumps anti-correlated with vol jumps | jumps matter -> use jump-aware tails for liquidation |
| 2112.06807 | hedging BTC options under SVCJ / GARCH-KDE | skip (options) |
| 2207.02989 | robust IV calibration with wide bid-ask | skip (options) |
| 2208.12614 | market-regime clustering + implied SV model | regime clustering idea only |
| 2310.09622 | jump-diffusion with Google searches; NN PDE solver | skip |
| 2401.00539 | short-time ATM IV for inverse options (Malliavin) | skip |
| 2401.02049 | BTC historical vs GARCH vs implied vol | skip |
| 2506.14614 | options on crypto futures: Kou/Bates best, BS worst | jumps + SV again; skip otherwise |
| 2608.27575 | rough Bergomi for Deribit inverse options, H ~ 0.01–0.06 | vol is rough -> smooth RV before using it |
| 2203.16666 | Hawkes model of block arrivals and price jumps | jump clustering: after a jump expect more (refractory logic) |
| 2504.02281 | FinRL contests 2023–25 benchmark | ensembles recommended; skip otherwise |
| 2607.15258 | XGBoost + SHAP sentiment classification from on-chain data | skip |
