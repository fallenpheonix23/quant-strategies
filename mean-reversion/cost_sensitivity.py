"""Transaction-cost sensitivity of the walk-forward OOS strategy.

Costs are the dominant drag. The project spec assumes 0.1% per turnover, which is
conservative for liquid S&P large-caps (realistic all-in is ~1-5 bps). This sweeps
the cost to find the break-even level and the Sharpe at realistic costs.

  python cost_sensitivity.py --data pre2021
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import portfolio, wf_engine
from tune import load_dataset

COSTS = [0.0, 0.0001, 0.0002, 0.0005, 0.001, 0.002]  # 0, 1, 2, 5, 10, 20 bps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pre2021")
    ap.add_argument("--entry-z", type=float, default=config.ENTRY_Z)
    ap.add_argument("--exit-z", type=float, default=config.EXIT_Z)
    ap.add_argument("--z-window", type=int, default=config.ZSCORE_WINDOW)
    args = ap.parse_args()

    prices, cfg, windows, screens = load_dataset(args.data)
    rows = []
    for c in COSTS:
        ret = wf_engine.stitch_oos(prices, windows, screens, config.TOP_N_PAIRS,
                                   hl_max=None, entry_z=args.entry_z,
                                   exit_z=args.exit_z, z_window=args.z_window,
                                   txn_cost=c)
        m = portfolio.metrics(ret, ann=cfg["ann"])
        rows.append({"cost_bps": round(c * 1e4, 1), "sharpe": round(m["sharpe"], 2),
                     "cagr": round(m["annualised_return_cagr"], 4),
                     "total": round(m["total_return"], 4),
                     "mdd": round(m["max_drawdown"], 3)})
    tbl = pd.DataFrame(rows)
    print(f"\n=== cost sensitivity ({args.data}, same-sector, entry_z="
          f"{args.entry_z}, exit_z={args.exit_z}, win={args.z_window}) ===")
    print(tbl.to_string(index=False))
    tbl.to_csv(f"outputs/cost_sensitivity_{args.data}.csv", index=False)


if __name__ == "__main__":
    main()
