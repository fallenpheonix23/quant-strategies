"""Purged walk-forward validation of the half-life pair filter.

The earlier improvement selected pairs (cointegration + half-life) on the FULL
sample, so it carried look-ahead. Here everything that picks pairs uses only a
trailing training window; trades are taken on the next, unseen window; the
out-of-sample windows are stitched into one equity curve.

At each rebalance, on the TRAIN window only, we:
  1. screen all pairs in a fixed universe subset for cointegration (p<0.05),
  2. fit OLS hedge ratio + OU half-life,
  3. select the top-N pairs by p-value — once with NO filter, once keeping only
     half-life <= HL_MAX.
We then trade each selected pair over the TEST window (rolling z-score signal,
regime filter, costs) using the train-derived beta, equal-weight the pairs, and
record the OOS returns. Comparing the two stitched curves shows whether the
half-life filter genuinely helps out-of-sample.

Usage:  python walkforward_portfolio.py [--universe 120] [--train 504] [--test 126]
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import data, spread as sp, signals, regime, backtest, portfolio


def screen_window(train_px: pd.DataFrame, min_corr: float, pvalue: float):
    """Cointegration screen on one training window. Returns DataFrame
    [s1, s2, pvalue, half_life] for pairs that pass p<pvalue."""
    cols = list(train_px.columns)
    corr = train_px.corr()
    rows = []
    for s1, s2 in itertools.combinations(cols, 2):
        if abs(corr.at[s1, s2]) < min_corr:
            continue
        a, b = train_px[s1].values, train_px[s2].values
        try:
            _, pval, _ = coint(a, b)
        except Exception:
            continue
        if pval < pvalue:
            spread_tr, _, _ = sp.static_spread(train_px[s1], train_px[s2])
            hl = sp.half_life(spread_tr)
            rows.append({"s1": s1, "s2": s2, "pvalue": float(pval),
                         "half_life": hl})
    df = pd.DataFrame(rows)
    return df.sort_values("pvalue").reset_index(drop=True) if not df.empty else df


def oos_pair_returns(prices, s1, s2, train_idx, test_idx, warmup):
    """OOS net-return series for one pair over test_idx, using train-window beta
    and a warmup tail so the rolling z-score/regime are valid at the test start."""
    a_all, b_all = prices[s1], prices[s2]
    # hedge ratio from the training window only (no look-ahead)
    _, alpha, beta = sp.static_spread(a_all.loc[train_idx], b_all.loc[train_idx])
    start_pos = prices.index.get_loc(test_idx[0])
    ext = prices.index[max(0, start_pos - warmup): start_pos + len(test_idx)]
    a, b = a_all.loc[ext], b_all.loc[ext]
    spread = a - (alpha + beta * b)
    z = sp.rolling_zscore(spread, config.ZSCORE_WINDOW)
    tradable = regime.tradable_mask(spread)
    pos = signals.generate_positions(z, tradable=tradable)
    bt = backtest.run_backtest(a, b, pos, beta)
    return bt["net_ret"].reindex(test_idx).fillna(0.0)


def run_variant(prices, universe, screens, test_windows, top_n, hl_max, warmup):
    """Stitch OOS returns selecting top_n pairs per window (optionally filtered
    by half-life). ``screens`` is the per-window candidate DataFrame (reused)."""
    parts = []
    picks_log = []
    for (train_idx, test_idx), cand in zip(test_windows, screens):
        if cand.empty:
            continue
        sel = cand
        if hl_max is not None:
            sel = sel[(sel["half_life"] > 0) & (sel["half_life"] <= hl_max)]
        sel = sel.head(top_n)
        if sel.empty:
            continue
        cols = [oos_pair_returns(prices, r["s1"], r["s2"], train_idx, test_idx,
                                 warmup) for _, r in sel.iterrows()]
        port = pd.concat(cols, axis=1).mean(axis=1)
        parts.append(port)
        picks_log.append({"test_end": str(test_idx[-1].date()),
                          "n_candidates": len(cand), "n_selected": len(sel),
                          "median_hl": round(float(sel["half_life"].median()), 1)})
    stitched = pd.concat(parts).sort_index()
    return stitched, pd.DataFrame(picks_log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", type=int, default=120)
    ap.add_argument("--train", type=int, default=config.WF_TRAIN)
    ap.add_argument("--test", type=int, default=config.WF_TEST)
    ap.add_argument("--min-corr", type=float, default=0.7)
    args = ap.parse_args()

    prices = data.clean_prices(data.download_prices([]))
    spy = data.get_benchmark("SPY")

    # fixed, reproducible universe subset (unbiased w.r.t. the strategy)
    rng = np.random.RandomState(config.SEED)
    cols = sorted(prices.columns)
    subset = sorted(rng.choice(cols, size=min(args.universe, len(cols)),
                               replace=False))
    prices = prices[subset]
    print(f"[wf] universe subset: {len(subset)} tickers, "
          f"{len(subset)*(len(subset)-1)//2} candidate pairs/window")

    idx = prices.index
    n = len(idx)
    warmup = max(config.VOL_WINDOW, config.ZSCORE_WINDOW) + 5

    # build rebalance windows and screen each TRAIN block ONCE (reused by both
    # variants — the candidate set is identical, only the selection differs)
    test_windows, screens = [], []
    start = args.train
    while start + args.test <= n:
        train_idx = idx[start - args.train: start]
        test_idx = idx[start: start + args.test]
        cand = screen_window(prices.loc[train_idx], args.min_corr, config.COINT_PVALUE)
        test_windows.append((train_idx, test_idx))
        screens.append(cand)
        print(f"[wf] window -> test ends {test_idx[-1].date()}: "
              f"{len(cand)} cointegrated candidates")
        start += args.test

    variants = {
        "WF no filter": None,
        f"WF half-life<= {config.HL_MAX:g}d": config.HL_MAX,
    }
    results = {}
    for name, hl in variants.items():
        ret, log = run_variant(prices, subset, screens, test_windows,
                               config.TOP_N_PAIRS, hl, warmup)
        spy_a = spy.reindex(ret.index).ffill()
        m = portfolio.metrics(ret, market=spy_a)
        results[name] = (ret, m)
        print(f"\n=== {name}  (OOS {m['period_start']} -> {m['period_end']}) ===")
        print(f"  total return {m['total_return']:+.2%} | CAGR "
              f"{m['annualised_return_cagr']:+.2%} | Sharpe {m['sharpe']:.2f} | "
              f"vol {m['ann_volatility']:.2%} | maxDD {m['max_drawdown']:.2%} | "
              f"alpha {m['alpha_annual']:+.2%} | beta {m['beta']:+.3f}")

    # plot stitched OOS curves
    fig, ax = plt.subplots(figsize=(13, 6))
    for name, (ret, _) in results.items():
        eq = (1 + ret).cumprod()
        ax.plot(eq.index, eq.values, lw=1.4, label=name)
    ax.axhline(1.0, color="black", lw=0.6)
    ax.set_title("Purged walk-forward OOS equity — half-life filter vs none")
    ax.set_ylabel("growth of $1 (out-of-sample)")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(config.OUTPUT_DIR, "walkforward_portfolio.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[wf] OOS equity plot -> {path}")

    table = pd.DataFrame({k: v[1] for k, v in results.items()}).T
    table.to_csv(os.path.join(config.OUTPUT_DIR, "walkforward_portfolio.csv"))
    print(f"[wf] metrics -> {os.path.join(config.OUTPUT_DIR, 'walkforward_portfolio.csv')}")


if __name__ == "__main__":
    main()
