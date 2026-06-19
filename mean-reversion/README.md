# Quantitative Mean Reversion — Z-Score, Bollinger & Cointegration Pairs

A vectorised research pipeline for mean-reversion trading: single-asset z-score
and Bollinger-band strategies, plus cointegration-based **pairs trading** with
both a **static OLS** hedge ratio and a **dynamic Kalman-filter** hedge ratio.

Mean reversion is the tendency of prices to revert toward a long-run average. It
pays off in range-bound, low-volatility regimes and bleeds in trending ones —
hence the built-in volatility **regime filter** and **walk-forward** validation.

## What it does

1. Downloads ~5y of daily adjusted closes for the **S&P 500** (yfinance, cached to CSV).
2. Screens every pair for cointegration (statsmodels **Engle-Granger**, p < 0.05).
3. Builds a cointegration **heatmap** of the top pairs.
4. For the top-N pairs: OLS spread, **Ornstein-Uhlenbeck half-life**, static + Kalman hedge ratios.
5. Generates **z-score signals** — enter `|z|>2`, exit `|z|<0.5`, stop `|z|>3.5`.
6. **Vectorised backtest** with 0.1% transaction cost per unit turnover.
7. **Regime filter**: no new trades when 60-day realised vol is above its expanding 80th percentile.
8. **Walk-forward** optimisation of the entry-z threshold (no look-ahead).
9. **Single-asset** z-score + Bollinger baseline.
10. **Static vs Kalman** summary table + equity curves.

## Layout

```
mean-reversion/
├── config.py            # all tunables (thresholds, windows, costs, paths)
├── run.py               # end-to-end pipeline / CLI entry point
├── requirements.txt
├── data/                # cached prices.csv
├── outputs/             # figures + CSV tables (generated)
└── src/
    ├── universe.py      # S&P 500 constituents (Wikipedia, with fallback)
    ├── data.py          # download + cache + clean
    ├── cointegration.py # Engle-Granger screen + p-value matrix
    ├── spread.py        # OLS hedge ratio, rolling z-score, OU half-life
    ├── kalman.py        # dynamic hedge ratio (manual KF, data-scaled noise)
    ├── signals.py       # entry/exit/stop position state machine
    ├── regime.py        # rolling-vol regime filter (no look-ahead)
    ├── backtest.py      # vectorised PnL, costs, Sharpe/MDD/win-rate
    ├── walkforward.py   # walk-forward entry-z optimisation
    ├── single_asset.py  # z-score + Bollinger single-asset strategies
    └── plots.py         # all figures
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python run.py                              # full S&P 500 (slow first run)
.venv/bin/python run.py --max-tickers 60 --min-corr 0.6   # faster subset
.venv/bin/python run.py --refresh                    # force a fresh download
```

Outputs land in `outputs/`: `cointegration_heatmap.png`, `cointegrated_pairs.csv`,
per-pair `spread_signals_*.png` / `hedge_ratio_*.png` / `equity_*.png`,
`half_life.png`, `bollinger_*.png`, and `summary_static_vs_kalman.csv`.

## Win/loss study & strategy improvement

`analyze_trades.py` collects ~5k round-trip trades, samples 500 winners / 500
losers, and finds what separates them (group means + standardised logistic
regression, pseudo-R² ≈ 0.55). `improve_strategy.py` then tests the actionable
levers. Key findings:

- **Holding period dominates** win/loss: ≤7-day trades win ~90%, >13-day trades
  win ~10%. But a **time stop makes things worse** — `hold_days` is an *outcome*,
  not a cause; cutting trades early just locks in losses and kills slow winners.
- **The half-life filter is the big win.** Trading only fast-mean-reverting
  pairs (OU half-life ≤ `HL_MAX`=18d) lifts trade win rate **66%→69%** (up to 75%
  at ≤12d) and roughly doubles portfolio Sharpe **0.91→1.77**, CAGR **2.9%→7.0%**,
  alpha **2.6%→6.5%**, with lower drawdown and beta still ~0.02 (market-neutral).
- Tighter stop-loss and direction had negligible effect.

The filter is wired into `run.py` (`--hl-max`, default `config.HL_MAX`) and
`report.py`.

### Walk-forward reality check (important)

`walkforward_portfolio.py` runs a **purged walk-forward**: at each rebalance it
re-screens cointegration, re-fits half-life, and re-selects pairs on a *trailing*
window only, then trades them out-of-sample, stitching the OOS windows. This is
the bias-free test of the half-life filter.

**Verdict: the half-life improvement does NOT survive.** Out-of-sample (2023-08
→ 2026-02), both variants are essentially flat — no filter Sharpe **0.20**
(+1.05% total), half-life≤18 Sharpe **-0.02** (-0.18% total). The filter is
marginally *worse* OOS. The dramatic in-sample gain (Sharpe 0.91→1.77) was
**look-ahead bias** from selecting pairs on the full sample.

Honest takeaway: this raw cointegration pairs strategy has little durable edge in
2023-2026; both beta and alpha are ~0 out-of-sample. The book is genuinely
market-neutral, but "market-neutral and flat" is the realistic, validated
result. In-sample-tuned metrics should be treated as upper bounds, not
expectations.

`report.py` prints the portfolio-level backtest (return, CAGR, Sharpe, alpha,
beta, vol, drawdown) vs SPY and writes `portfolio_metrics.csv` + `portfolio_vs_spy.png`.

## Multi-regime study: intraday, pre-2021, sectors, tuning

To find durable edge we extended the walk-forward across data regimes and added
fundamental constraints, then tuned everything honestly (tune on one regime,
validate on the others). Scripts: `exp_walkforward.py` (regimes + same-sector),
`tune.py` (cross-regime grid search), `cost_sensitivity.py`.

**Data note:** yfinance can't supply long-history HFT data. "Intraday" here means
**hourly bars over ~2 years** (1-min is 7 days only; 1-h is 730 days). Plug a
tick/minute source into `data.download_panel` for true HFT.

### Results (purged walk-forward, out-of-sample)

- **Same-sector constraint** (GICS sectors from Wikipedia, `cointegration.screen_pairs(sectors=...)`)
  lowers volatility (more economically-linked pairs) but does **not** create edge.
- **Tuning** (288 combos) — every top config converges on *fewer, longer trades*
  (entry 1.5, exit at mean, window 40, wide stop). Best dev Sharpe only **0.22**.
  These are now the `config.py` defaults. The search itself fingered turnover/cost
  as the binding constraint.
- **Cost sensitivity is the punchline** (`outputs/cost_sensitivity.png`). Gross
  (0 bps) vs the spec's 10 bps:

  | regime | gross Sharpe | @1-2 bps | @10 bps | break-even |
  |---|---|---|---|---|
  | pre-2021 daily | **+0.50** | +0.43-0.46 | +0.14 | ~15 bps |
  | intraday hourly | **+0.37** | +0.05-0.21 | −1.22 | ~2 bps |
  | recent daily (2021-26) | **−0.08** | <0 | −0.32 | never |

### Conclusions

1. **Real mean-reversion signal exists gross** in pre-2021 daily and intraday
   hourly — but **not** in recent daily; that alpha has decayed (well-documented
   for equity pairs post-2015).
2. **Transaction cost is the killer.** At the spec's 10 bps only pre-2021 stays
   positive. At realistic large-cap costs (1-2 bps) pre-2021 (~0.45) is genuinely
   tradeable and intraday is marginal.
3. **"High frequency" has gross edge but breaks even at ~2 bps** — it only works
   for ultra-low-cost, low-latency players, not at retail costs. Higher frequency
   amplified cost drag, not profit.

The deployable takeaway: this is a low-cost-execution game on slower (daily)
horizons; chasing frequency without sub-2-bps costs makes it worse.

## Implementation notes & gotchas

- **Kalman observation noise is data-scaled.** On raw dollar prices, a tiny
  `obs_cov` makes the filter overfit every tick and collapse the hedged spread
  to noise (every trade then loses to costs). We default `obs_cov` to the
  variance of the static OLS residual so the hedge ratio adapts on a tradeable
  timescale. The static and Kalman strategies use the *same* rolling-z-score
  signal, so the comparison isolates the effect of the time-varying beta.
- **No look-ahead.** Positions are lagged before PnL; the regime threshold uses
  an *expanding* (shifted) quantile; walk-forward picks thresholds only on the
  in-sample block.
- **Correlation pre-filter** (`--min-corr`) trims the O(n²) pair search;
  cointegrated series are almost always strongly correlated. Set it to 0 to test
  literally every pair.
- **Regime matters.** Over 2021–2026 (largely trending/volatile) raw pairs
  Sharpes are modest-to-negative — consistent with mean reversion underperforming
  outside range-bound markets. Walk-forward and the regime filter are what make
  the difference.
