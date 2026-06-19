"""Walk-forward experiments across regimes: recent daily, pre-2021 daily, and
intraday hourly — with optional same-sector pair constraints.

Runs the purged walk-forward engine and prints OOS metrics for several variants
so we can see where (if anywhere) the pairs strategy has durable edge.

  python exp_walkforward.py --data pre2021
  python exp_walkforward.py --data intraday
  python exp_walkforward.py --data recent
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import data, universe, portfolio, wf_engine

# dataset -> (cache, interval, bars/year, train, test, min_corr, warmup)
DATASETS = {
    "recent":   dict(cache=config.PRICE_CACHE, ann=252, train=504, test=126,
                     min_corr=0.7),
    "pre2021":  dict(cache="data/prices_pre2021.csv", ann=252, train=504,
                     test=126, min_corr=0.7),
    "intraday": dict(cache="data/prices_intraday.csv", ann=1638, train=910,
                     test=455, min_corr=0.7),   # ~7 bars/day; 130d train,65d test
}


def load_benchmark(dataset, index):
    """Best-effort SPY series aligned to the panel; None if unavailable."""
    try:
        if dataset == "intraday":
            spy = data.download_panel(["SPY"], "data/spy_intraday.csv",
                                      period="730d", interval="1h").iloc[:, 0]
        elif dataset == "pre2021":
            spy = data.download_panel(["SPY"], "data/spy_pre2021.csv",
                                      start="2012-01-01", end="2021-01-01").iloc[:, 0]
        else:
            spy = data.get_benchmark("SPY")
        spy.index = pd.to_datetime(spy.index, utc=True, errors="coerce")
        return spy.reindex(index).ffill()
    except Exception as exc:
        print(f"[exp] benchmark unavailable ({exc})")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=list(DATASETS), default="pre2021")
    ap.add_argument("--universe", type=int, default=0,
                    help="cap universe (0 = all available)")
    args = ap.parse_args()
    cfg = DATASETS[args.data]

    raw = pd.read_csv(cfg["cache"], index_col=0)
    raw.index = pd.to_datetime(raw.index, utc=True, errors="coerce")
    raw = raw[raw.index.notna()]
    prices = data.clean_prices(raw)
    if args.universe:
        prices = prices[sorted(prices.columns)[:args.universe]]
    sectors = universe.get_sectors()
    print(f"[exp] {args.data}: {prices.shape[1]} tickers x {prices.shape[0]} "
          f"bars ({prices.index[0].date()} -> {prices.index[-1].date()})")

    windows_all, screens_all = wf_engine.build_windows(
        prices, cfg["train"], cfg["test"], cfg["min_corr"],
        config.COINT_PVALUE, sectors=None)
    windows_sec, screens_sec = wf_engine.build_windows(
        prices, cfg["train"], cfg["test"], cfg["min_corr"],
        config.COINT_PVALUE, sectors=sectors)
    nc = np.mean([len(s) for s in screens_all]) if screens_all else 0
    ncs = np.mean([len(s) for s in screens_sec]) if screens_sec else 0
    print(f"[exp] avg candidates/window: all-pairs {nc:.0f}, same-sector {ncs:.0f}")

    variants = {
        "all-pairs, no hl-filter": (windows_all, screens_all, None),
        f"all-pairs, hl<= {config.HL_MAX:g}": (windows_all, screens_all, config.HL_MAX),
        "same-sector, no hl-filter": (windows_sec, screens_sec, None),
        f"same-sector, hl<= {config.HL_MAX:g}": (windows_sec, screens_sec, config.HL_MAX),
    }

    curves, rows = {}, []
    for name, (win, scr, hl) in variants.items():
        ret = wf_engine.stitch_oos(prices, win, scr, config.TOP_N_PAIRS, hl)
        if ret.empty:
            print(f"  {name}: no trades"); continue
        bench = load_benchmark(args.data, ret.index)
        m = portfolio.metrics(ret, market=bench, ann=cfg["ann"])
        curves[name] = ret
        rows.append({"variant": name, **{k: round(m[k], 4) for k in
                     ("total_return", "annualised_return_cagr", "sharpe",
                      "ann_volatility", "max_drawdown")},
                     "alpha_ann": round(m.get("alpha_annual", float("nan")), 4),
                     "beta": round(m.get("beta", float("nan")), 3)})
        print(f"  {name}: Sharpe {m['sharpe']:.2f}, CAGR "
              f"{m['annualised_return_cagr']:+.2%}, total "
              f"{m['total_return']:+.2%}, vol {m['ann_volatility']:.2%}, "
              f"beta {m.get('beta', float('nan')):+.3f}")

    table = pd.DataFrame(rows).set_index("variant")
    print("\n" + "=" * 90)
    print(f"WALK-FORWARD OOS — {args.data}")
    print("=" * 90)
    print(table.to_string())
    table.to_csv(f"outputs/wf_{args.data}.csv")

    fig, ax = plt.subplots(figsize=(13, 6))
    for name, ret in curves.items():
        ax.plot((1 + ret).cumprod(), lw=1.3, label=name)
    ax.axhline(1.0, color="black", lw=0.6)
    ax.set_title(f"Walk-forward OOS equity — {args.data}")
    ax.set_ylabel("growth of $1 (OOS)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"outputs/wf_{args.data}.png", dpi=120)
    print(f"\n[exp] saved outputs/wf_{args.data}.csv + .png")


if __name__ == "__main__":
    main()
