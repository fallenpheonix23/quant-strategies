"""End-to-end: NSE/BSE momentum + half-Kelly strategy.

  1. build a liquid NSE+BSE universe (Nifty 500 + fallback)
  2. download/cache ~8y daily prices (INR)
  3. monthly: rank by risk-adjusted 12-1 momentum, take top-N (greatest upside)
  4. size with half-Kelly (long-only, capped), rebalance monthly with costs
  5. report metrics vs Nifty + plots + current picks

  python run.py                 # full universe (slow first run)
  python run.py --refresh       # re-download
  python run.py --top-n 15
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import universe, data, backtest, plots


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--top-n", type=int, default=config.RANK_TOP_N)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--max-names", type=int, default=0,
                   help="cap universe size for a faster run (0 = all)")
    return p.parse_args()


def main():
    args = parse_args()
    pd.set_option("display.width", 140)

    uni = universe.get_universe()
    tickers = uni["symbol"].tolist()
    if args.max_names:
        tickers = tickers[:args.max_names]
    print(f"[run] universe: {len(tickers)} tickers")

    prices = data.download_prices(tickers, force=args.refresh)
    prices = data.clean_prices(prices)
    print(f"[run] usable panel: {prices.shape[1]} tickers x {prices.shape[0]} "
          f"days ({prices.index[0].date()} -> {prices.index[-1].date()})")

    res = backtest.run_backtest(prices, top_n=args.top_n)
    bench = data.get_benchmark()
    m = backtest.metrics(res["net_ret"], benchmark=bench,
                         turnover=res["turnover"])

    print("\n" + "=" * 64)
    print("MOMENTUM + HALF-KELLY  —  backtest")
    print("=" * 64)
    print(f"  period            : {m['period_start']} -> {m['period_end']}  "
          f"({m['years']} yrs)")
    print(f"  total return      : {m['total_return']:+.2%}")
    print(f"  annualised (CAGR) : {m['cagr']:+.2%}")
    print(f"  ann. volatility   : {m['ann_vol']:.2%}")
    print(f"  Sharpe            : {m['sharpe']:.2f}")
    print(f"  Sortino           : {m['sortino']:.2f}")
    print(f"  Calmar            : {m['calmar']:.2f}")
    print(f"  max drawdown      : {m['max_drawdown']:.2%}")
    print(f"  hit rate (daily)  : {m['hit_rate_daily']:.1%}")
    print(f"  ann. turnover     : {m.get('ann_turnover', float('nan')):.1f}x")
    print(f"  alpha (annual)    : {m['alpha_annual']:+.2%}")
    print(f"  beta vs {config.BENCHMARK:7s}  : {m['beta']:+.3f}  (R^2 {m['r_squared']:.3f})")
    print(f"  --- {config.BENCHMARK} buy & hold (same window) ---")
    print(f"  benchmark CAGR    : {m['bench_cagr']:+.2%}")
    print(f"  benchmark Sharpe  : {m['bench_sharpe']:.2f}")

    # current allocation (latest rebalance)
    last = res["reb_dates"][-1]
    w = res["targets"][last]
    w = w[w > 0].sort_values(ascending=False)
    picks = pd.DataFrame({"weight": w.round(4)})
    picks.index = [t.replace(".NS", "").replace(".BO", "") for t in picks.index]
    print(f"\n[run] current picks (as of {last.date()}, gross "
          f"{w.sum():.0%} invested):")
    print(picks.to_string())
    picks.to_csv(os.path.join(config.OUTPUT_DIR, "current_picks.csv"))
    res["holdings"].to_csv(os.path.join(config.OUTPUT_DIR, "holdings.csv"))
    pd.Series(m).to_csv(os.path.join(config.OUTPUT_DIR, "metrics.csv"))

    plots.equity_vs_benchmark(res["equity"], bench)
    plots.drawdown(res["equity"])
    plots.exposure(res["holdings"])
    print(f"\n[run] done. Outputs in {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
