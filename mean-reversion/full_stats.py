"""Consolidated performance statistics for the tuned mean-reversion strategy.

Runs the walk-forward OOS strategy (tuned params, same-sector pairs) on each
regime — recent daily, pre-2021 daily, intraday hourly — at three cost levels
(gross 0 bps, realistic 2 bps, spec 10 bps), and reports the full metric set
including alpha/beta vs SPY. Also includes SPY buy & hold for context.

  python full_stats.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as scs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import portfolio, wf_engine
from tune import load_dataset
from exp_walkforward import load_benchmark

TUNED = dict(entry_z=config.ENTRY_Z, exit_z=config.EXIT_Z,
             stop_z=config.STOP_Z, z_window=config.ZSCORE_WINDOW, hl_max=None)
COSTS = {"gross (0bps)": 0.0, "realistic (2bps)": 0.0002, "spec (10bps)": 0.001}


def extended_stats(ret: pd.Series, market, ann: int) -> dict:
    r = ret.dropna()
    m = portfolio.metrics(r, market=market, ann=ann)
    neg = r[r < 0]
    downside = neg.std()
    sortino = float(r.mean() / downside * np.sqrt(ann)) if downside else float("nan")
    calmar = float(m["annualised_return_cagr"] / abs(m["max_drawdown"])) \
        if m["max_drawdown"] else float("nan")
    wins, losses = r[r > 0], r[r < 0]
    return {
        "n_bars": len(r),
        "total_return": m["total_return"],
        "cagr": m["annualised_return_cagr"],
        "ann_vol": m["ann_volatility"],
        "bar_std": m["daily_std"],
        "sharpe": m["sharpe"],
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": m["max_drawdown"],
        "alpha_ann": m.get("alpha_annual", float("nan")),
        "beta": m.get("beta", float("nan")),
        "r2_vs_spy": m.get("r_squared", float("nan")),
        "hit_rate": float((r > 0).mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "best_bar": float(r.max()),
        "worst_bar": float(r.min()),
        "skew": float(scs.skew(r)),
        "kurtosis": float(scs.kurtosis(r)),
    }


def fmt_block(name, s):
    pct = lambda x: f"{x:+.2%}"
    print(f"\n### {name}  ({s['n_bars']} bars)")
    print(f"  total return     {pct(s['total_return'])}")
    print(f"  annualised (CAGR){pct(s['cagr'])}")
    print(f"  annual vol       {s['ann_vol']:.2%}")
    print(f"  per-bar std      {s['bar_std']:.4%}")
    print(f"  Sharpe           {s['sharpe']:+.2f}")
    print(f"  Sortino          {s['sortino']:+.2f}")
    print(f"  Calmar           {s['calmar']:+.2f}")
    print(f"  max drawdown     {s['max_drawdown']:.2%}")
    print(f"  alpha (annual)   {pct(s['alpha_ann'])}")
    print(f"  beta vs SPY      {s['beta']:+.3f}   (R^2 {s['r2_vs_spy']:.3f})")
    print(f"  hit rate         {s['hit_rate']:.1%}")
    print(f"  avg win / loss   {pct(s['avg_win'])} / {pct(s['avg_loss'])}")
    print(f"  best / worst bar {pct(s['best_bar'])} / {pct(s['worst_bar'])}")
    print(f"  skew / kurtosis  {s['skew']:+.2f} / {s['kurtosis']:+.2f}")


def main():
    all_rows = []
    for ds in ("recent", "pre2021", "intraday"):
        prices, cfg, windows, screens = load_dataset(ds)
        ann = cfg["ann"]
        print("\n" + "=" * 70)
        print(f"REGIME: {ds}   (annualisation = {ann} bars/yr)")
        print("=" * 70)
        for cname, cost in COSTS.items():
            ret = wf_engine.stitch_oos(prices, windows, screens,
                                       config.TOP_N_PAIRS, txn_cost=cost, **TUNED)
            if ret.empty:
                continue
            bench = load_benchmark(ds, ret.index)
            s = extended_stats(ret, bench, ann)
            fmt_block(f"{ds} — {cname}", s)
            all_rows.append({"regime": ds, "cost": cname, **s})

    table = pd.DataFrame(all_rows)
    table.to_csv("outputs/full_stats.csv", index=False)
    print("\n[stats] full table -> outputs/full_stats.csv")
    # compact pivot of the headline metrics
    print("\n" + "=" * 70)
    print("HEADLINE SUMMARY (Sharpe | CAGR | alpha | beta)")
    print("=" * 70)
    for ds in table["regime"].unique():
        sub = table[table["regime"] == ds]
        print(f"\n{ds}:")
        for _, r in sub.iterrows():
            print(f"  {r['cost']:18s} Sharpe {r['sharpe']:+.2f} | CAGR "
                  f"{r['cagr']:+.2%} | alpha {r['alpha_ann']:+.2%} | "
                  f"beta {r['beta']:+.3f}")


if __name__ == "__main__":
    main()
