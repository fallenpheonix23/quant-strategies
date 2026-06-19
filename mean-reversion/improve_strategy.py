"""Data-driven strategy improvements from the win/loss study.

The study found holding period is the dominant win/loss driver (≤7d ~90% win,
>13d ~10% win), with slow / non-mean-reverting / high-adverse trades being the
losers. We test the actionable levers — a time stop, a half-life quality filter,
and a tighter stop-loss — on both trade win rate and portfolio P&L.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import data, trades, portfolio

N_PAIRS_TRADES = 150          # breadth for win-rate stats
TOP_N_PORT = config.TOP_N_PAIRS


def win_rate(prices, pairs, **kw) -> tuple[float, int]:
    df = trades.collect_trades(prices, pairs, N_PAIRS_TRADES, **kw)
    return df["win"].mean(), len(df)


def port_stats(prices, pairs, spy, **kw) -> dict:
    ret = portfolio.portfolio_returns(prices, pairs, top_n=TOP_N_PORT, **kw)
    spy_a = spy.reindex(ret.dropna().index).ffill()
    return portfolio.metrics(ret, market=spy_a)


def main():
    prices = data.clean_prices(data.download_prices([]))
    spy = data.get_benchmark("SPY")
    pairs = pd.read_csv(os.path.join(config.OUTPUT_DIR, "cointegrated_pairs.csv"))

    configs = {
        "base": {},
        "time_stop_12": {"max_hold": 12},
        "time_stop_10": {"max_hold": 10},
        "time_stop_8": {"max_hold": 8},
        "hl_filter_20": {"hl_max": 20},
        "tight_stop_3.0": {"stop_z": 3.0},
        "improved (hl<=20 + stop12 + stop_z3)":
            {"hl_max": 20, "max_hold": 12, "stop_z": 3.0},
    }

    rows = []
    for name, kw in configs.items():
        # win rate uses hl_max/max_hold/stop_z that extract_trades understands
        wr_kw = {k: v for k, v in kw.items() if k in ("max_hold", "hl_max")}
        # extract_trades supports stop_z too
        if "stop_z" in kw:
            wr_kw["stop_z"] = kw["stop_z"]
        wr, n = win_rate(prices, pairs, **wr_kw)
        ps = port_stats(prices, pairs, spy, **kw)
        rows.append({
            "config": name, "trade_win_rate": round(wr, 3), "n_trades": n,
            "port_total_ret": round(ps["total_return"], 3),
            "port_cagr": round(ps["annualised_return_cagr"], 4),
            "port_sharpe": round(ps["sharpe"], 2),
            "port_vol": round(ps["ann_volatility"], 4),
            "port_mdd": round(ps["max_drawdown"], 3),
            "alpha_ann": round(ps["alpha_annual"], 4),
            "beta": round(ps["beta"], 3),
        })
        print(f"  done: {name}")

    table = pd.DataFrame(rows).set_index("config")
    print("\n" + "=" * 100)
    print("STRATEGY IMPROVEMENT SWEEP")
    print("=" * 100)
    print(table.to_string())
    table.to_csv(os.path.join(config.OUTPUT_DIR, "improvement_sweep.csv"))
    print(f"\nsaved -> {os.path.join(config.OUTPUT_DIR, 'improvement_sweep.csv')}")


if __name__ == "__main__":
    main()
