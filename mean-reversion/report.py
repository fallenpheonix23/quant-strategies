"""Portfolio backtest report: 5y return, CAGR, Sharpe, alpha, beta, vol.

Builds the equal-weight top-N pairs portfolio (static and Kalman hedge), prints
a metrics table benchmarked against SPY, and plots strategy vs SPY equity.

Usage:  python report.py            (uses cached prices + cointegrated_pairs.csv)
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import data, portfolio


def _fmt(m: dict) -> str:
    lines = [
        f"  period            : {m['period_start']} -> {m['period_end']}  "
        f"({m['years']} yrs)",
        f"  total return      : {m['total_return']:+.2%}",
        f"  annualised (CAGR) : {m['annualised_return_cagr']:+.2%}",
        f"  ann. volatility   : {m['ann_volatility']:.2%}",
        f"  daily std dev     : {m['daily_std']:.4%}",
        f"  Sharpe (rf=0)     : {m['sharpe']:.2f}",
        f"  max drawdown      : {m['max_drawdown']:.2%}",
    ]
    if "beta" in m:
        lines += [
            f"  alpha (annual)    : {m['alpha_annual']:+.2%}",
            f"  beta (vs SPY)     : {m['beta']:+.3f}",
            f"  R^2 vs SPY        : {m['r_squared']:.3f}",
        ]
    return "\n".join(lines)


def main():
    prices = data.clean_prices(data.download_prices([]))
    spy = data.get_benchmark("SPY")
    pairs = pd.read_csv(os.path.join(config.OUTPUT_DIR, "cointegrated_pairs.csv"))

    results = {}
    for hedge in ("static", "kalman"):
        ret = portfolio.portfolio_returns(prices, pairs, hedge=hedge,
                                          hl_max=config.HL_MAX or None)
        spy_aligned = spy.reindex(ret.dropna().index).ffill()
        m = portfolio.metrics(ret, market=spy_aligned)
        results[hedge] = (ret, m)
        print(f"\n=== {hedge.upper()} hedge — top-{config.TOP_N_PAIRS} pairs, "
              f"equal-weight portfolio ===")
        print(_fmt(m))

    # benchmark (buy & hold SPY) over the same window for context
    ret_static = results["static"][0].dropna()
    spy_win = spy.reindex(ret_static.index).ffill()
    spy_ret = spy_win.pct_change()
    m_spy = portfolio.metrics(spy_ret)
    print("\n=== SPY buy & hold (same window) ===")
    print(_fmt(m_spy))

    # equity-curve plot: static, kalman, SPY
    fig, ax = plt.subplots(figsize=(13, 6))
    for hedge, (ret, _) in results.items():
        eq = (1 + ret.dropna()).cumprod()
        ax.plot(eq.index, eq.values, lw=1.3, label=f"{hedge} portfolio")
    spy_eq = (1 + spy_ret.dropna()).cumprod()
    ax.plot(spy_eq.index, spy_eq.values, lw=1.3, ls="--", color="grey",
            label="SPY buy & hold")
    ax.axhline(1.0, color="black", lw=0.6)
    ax.set_title(f"Portfolio equity vs SPY — top-{config.TOP_N_PAIRS} pairs")
    ax.set_ylabel("growth of $1")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(config.OUTPUT_DIR, "portfolio_vs_spy.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[report] equity plot -> {path}")

    # save metrics table
    table = pd.DataFrame({
        "static": results["static"][1],
        "kalman": results["kalman"][1],
        "SPY_buyhold": m_spy,
    }).T
    out = os.path.join(config.OUTPUT_DIR, "portfolio_metrics.csv")
    table.to_csv(out)
    print(f"[report] metrics table -> {out}")


if __name__ == "__main__":
    main()
