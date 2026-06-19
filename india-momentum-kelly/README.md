# India (NSE/BSE) Momentum + Kelly Allocation

A long-only, cross-sectional **momentum** strategy over a liquid **NSE + BSE**
universe, sized with the **half-Kelly** criterion. Each month it ranks every
stock by risk-adjusted 12-1 momentum, buys the top-N ("greatest upside"), and
allocates capital by Kelly — more to high-conviction, lower-risk names, capped
for diversification, holding cash when the edge is weak.

## How it works

1. **Universe** — Nifty 500 (NSE) via the NSE archive, with a curated ~120-name
   fallback. Most large Indian names are dual-listed, so `.NS` (NSE) tickers
   represent the cross-exchange universe; BSE-only names can be added as `.BO`.
2. **Data** — ~8y daily adjusted closes (INR) from yfinance, cached.
3. **Signal** — risk-adjusted **12-1 momentum**: trailing 12-month return,
   skipping the most recent month (avoids short-term reversal), divided by
   realised volatility. Highest score = greatest upside. Hold the top-N.
4. **Kelly sizing** — half-Kelly `f* = ½·Σ⁻¹μ` on the selected names, projected
   to long-only, single-name-capped (`MAX_WEIGHT`), gross-capped (`MAX_GROSS`).
   Covariance is shrunk toward its diagonal for stability. Gross < 100% means
   Kelly is holding cash because the edge is thin.
5. **Backtest** — month-end rebalance, weights applied with a 1-day lag (no
   look-ahead), 0.2% turnover cost (Indian all-in ≈ STT + brokerage + impact).
   Metrics vs the Nifty 50 (`^NSEI`): CAGR, Sharpe, Sortino, Calmar, alpha/beta,
   drawdown, turnover.

This is **out-of-sample by construction** — momentum uses only trailing data and
rebalances forward — so there's no full-sample selection bias (the trap from the
earlier pairs project). Long-only momentum is *not* market-neutral: expect a
meaningful positive beta to the Nifty; the value-add is the alpha on top.

## Layout

```
india-momentum-kelly/
├── config.py          # tunables (lookbacks, Kelly fraction, caps, costs)
├── run.py             # end-to-end pipeline
├── src/
│   ├── universe.py    # Nifty 500 / BSE fetch + fallback (.NS/.BO)
│   ├── data.py        # yfinance download + cache + clean (INR)
│   ├── momentum.py    # risk-adjusted 12-1 momentum, ranking
│   ├── kelly.py       # half-Kelly long-only weights
│   ├── backtest.py    # monthly-rebalance backtest + metrics
│   └── plots.py
├── data/              # cached prices + universe
└── outputs/           # equity/drawdown/exposure plots, metrics, picks
```

## Run

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py                 # full universe (slow first download)
.venv/bin/python run.py --top-n 15      # hold fewer names
.venv/bin/python run.py --max-names 100 # faster subset
.venv/bin/python run.py --refresh       # re-download prices
```

Outputs: `outputs/equity_vs_nifty.png`, `drawdown.png`, `exposure.png`,
`metrics.csv`, `current_picks.csv` (latest Kelly weights), `holdings.csv`.

## Key knobs (`config.py`)

- `RANK_TOP_N` — how many names to hold (breadth vs concentration).
- `KELLY_FRACTION` — 0.5 (half-Kelly). Lower = safer, higher = more aggressive.
- `MAX_WEIGHT` / `MAX_GROSS` — single-name and total-exposure caps.
- `MOM_LOOKBACK` / `MOM_SKIP` — momentum window (252 / 21 = 12-1).
- `TXN_COST` — 0.2% per turnover; raise for small/mid-caps.

## Caveats

- **Survivorship bias**: the universe is *today's* Nifty 500 backfilled, so
  delisted/relegated names are absent — backtest returns are optimistic.
- yfinance Indian data has occasional gaps/splits issues; cleaning drops
  short-history and penny names but isn't bulletproof.
- Half-Kelly on estimated μ/Σ is still aggressive; the realised drawdown
  (see `drawdown.png`) is the honest risk picture.
