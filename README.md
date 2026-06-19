# Quant Strategies

Two end-to-end quantitative trading research projects, built and validated with
honest, look-ahead-free backtesting. The thread running through both: **be
ruthless about overfitting and transaction costs** — the difference between a
backtest that prints money and a strategy that actually works.

```
quant-strategies/
├── mean-reversion/        # US equities: cointegration pairs + mean reversion
└── india-momentum-kelly/  # Indian equities (NSE/BSE): momentum + Kelly sizing
```

Each subfolder is self-contained with its own `README.md`, `requirements.txt`,
and `config.py`. Create a venv per project and `pip install -r requirements.txt`.

---

## 1. `mean-reversion/` — Statistical arbitrage on US equities

A vectorised mean-reversion research stack on the S&P 500: single-asset z-score
and Bollinger strategies, plus **cointegration pairs trading** with both a static
OLS hedge ratio and a dynamic **Kalman-filter** hedge ratio.

**Pipeline:** download/cache 5y daily prices → Engle-Granger cointegration screen
across all pairs → Ornstein-Uhlenbeck half-life → static + Kalman hedge ratios →
z-score signals (entry/exit/stop) → vectorised backtest with costs → volatility
regime filter → walk-forward optimisation.

**The story this project tells (and why it matters):**
1. The in-sample portfolio looked great — Sharpe **1.77**, +7%/yr, after a
   half-life "improvement" found in a win/loss study of 1,000 trades.
2. A **purged walk-forward** revealed most of that edge was **look-ahead bias**
   from selecting pairs on the full sample. Out-of-sample it was ~flat.
3. Extending across regimes (pre-2021 daily, intraday hourly) + same-sector
   constraints + cross-regime parameter tuning showed: **gross** mean-reversion
   edge exists pre-2021 (Sharpe ~0.5) and intraday (~0.4) but **not** in recent
   daily, and **transaction cost is the binding constraint** — the spec's 10 bps
   kills all but the slowest-turnover variant.

The honest takeaway — a flat-but-real conclusion beats a flattering overfit one —
is the whole point. See `mean-reversion/README.md` for the full write-up.

## 2. `india-momentum-kelly/` — Momentum + Kelly on NSE/BSE

A long-only, cross-sectional **momentum** strategy over the liquid Nifty 500
universe, sized with the **half-Kelly** criterion.

**Pipeline:** build a liquid NSE+BSE universe → cache ~8y daily prices (INR) →
monthly rank by risk-adjusted 12-1 momentum → take the top-N ("greatest upside")
→ size with half-Kelly (`f* = ½·Σ⁻¹μ`, long-only, capped, shrunk covariance) →
month-end rebalance with costs → metrics vs the Nifty 50.

Unlike the pairs project this is **out-of-sample by construction** (momentum uses
only trailing data, rebalanced forward). Backtest (~5y): CAGR **+37%**, Sharpe
**1.35**, alpha **+24%/yr** vs Nifty — *but* it carries meaningful **survivorship
bias** (today's index backfilled) and is high-beta/directional, not market-neutral.
See `india-momentum-kelly/README.md` for details and caveats.

---

## Methodology notes (shared across both)

- **No look-ahead.** Positions are lagged before P&L; thresholds and selections
  use only trailing data; walk-forward validation is purged.
- **Costs modelled explicitly.** Both projects charge per-turnover transaction
  costs and study sensitivity to them.
- **Reproducible.** All data is downloaded and cached (yfinance); regenerable
  caches are git-ignored, so a fresh clone rebuilds everything from `run.py`.

## Disclaimer

Research and educational code only. Backtested results carry survivorship,
selection, and cost-assumption biases and are **not** investment advice.

---
🤖 Built with [Claude Code](https://claude.com/claude-code)
