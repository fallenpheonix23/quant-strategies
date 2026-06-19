"""Walk-forward parameter tuning, with cross-regime validation.

Grid-searches the signal parameters (entry/exit/stop z, z-window, half-life cap)
on a *development* dataset using purged walk-forward OOS Sharpe, then re-runs the
single best config on the *other* regimes. A config that only looks good on the
dev set and dies elsewhere is overfit; one that survives is a real improvement.

The expensive cointegration screening is done once per dataset and reused across
all parameter combinations (the screen is independent of the z-score params).

  python tune.py --dev pre2021
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import data, universe, portfolio, wf_engine
from exp_walkforward import DATASETS, load_benchmark

GRID = {
    "entry_z": [1.0, 1.5, 2.0, 2.5],
    "exit_z":  [0.0, 0.5, 1.0],
    "stop_z":  [3.0, 4.0],
    "z_window": [15, 20, 30, 40],
    "hl_max":  [None, 18.0, 30.0],
}


def load_dataset(name, cap=200):
    cfg = DATASETS[name]
    raw = pd.read_csv(cfg["cache"], index_col=0)
    raw.index = pd.to_datetime(raw.index, utc=True, errors="coerce")
    raw = raw[raw.index.notna()]
    prices = data.clean_prices(raw)
    if cap:
        prices = prices[sorted(prices.columns)[:cap]]
    sectors = universe.get_sectors()
    windows, screens = wf_engine.build_windows(
        prices, cfg["train"], cfg["test"], cfg["min_corr"],
        config.COINT_PVALUE, sectors=sectors)   # same-sector candidates
    return prices, cfg, windows, screens


def evaluate(prices, cfg, windows, screens, params):
    ret = wf_engine.stitch_oos(
        prices, windows, screens, config.TOP_N_PAIRS,
        hl_max=params["hl_max"], entry_z=params["entry_z"],
        exit_z=params["exit_z"], stop_z=params["stop_z"],
        z_window=params["z_window"])
    if ret.empty:
        return None, None
    m = portfolio.metrics(ret, ann=cfg["ann"])
    return ret, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", choices=list(DATASETS), default="pre2021")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    print(f"[tune] development set: {args.dev}")
    prices, cfg, windows, screens = load_dataset(args.dev)

    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    print(f"[tune] searching {len(combos)} parameter combinations...")
    rows = []
    for i, p in enumerate(combos):
        ret, m = evaluate(prices, cfg, windows, screens, p)
        if m is None:
            continue
        rows.append({**p, "sharpe": m["sharpe"],
                     "cagr": m["annualised_return_cagr"],
                     "total": m["total_return"], "mdd": m["max_drawdown"]})
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(combos)} done")

    res = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    res.to_csv(f"outputs/tune_{args.dev}.csv", index=False)
    print(f"\n=== TOP {args.top} configs on {args.dev} (dev OOS) ===")
    print(res.head(args.top).to_string(index=False))
    print(f"\n=== WORST 3 (for reference) ===")
    print(res.tail(3).to_string(index=False))

    best = res.iloc[0].to_dict()
    best_p = {k: (None if (k == "hl_max" and pd.isna(best[k])) else best[k])
              for k in GRID}
    best_p["entry_z"] = float(best_p["entry_z"])
    best_p["exit_z"] = float(best_p["exit_z"])
    best_p["stop_z"] = float(best_p["stop_z"])
    best_p["z_window"] = int(best_p["z_window"])
    if best_p["hl_max"] is not None:
        best_p["hl_max"] = float(best_p["hl_max"])
    print(f"\n[tune] BEST config: {best_p}")

    # cross-regime validation
    print("\n" + "=" * 70)
    print("CROSS-REGIME VALIDATION of the best config")
    print("=" * 70)
    for ds in DATASETS:
        pr, c, w, s = load_dataset(ds)
        ret, m = evaluate(pr, c, w, s, best_p)
        tag = "  (DEV)" if ds == args.dev else ""
        if m is None:
            print(f"  {ds:9s}{tag}: no trades")
        else:
            print(f"  {ds:9s}{tag}: Sharpe {m['sharpe']:+.2f}, CAGR "
                  f"{m['annualised_return_cagr']:+.2%}, total "
                  f"{m['total_return']:+.2%}, mdd {m['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
