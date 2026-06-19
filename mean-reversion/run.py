"""End-to-end mean-reversion pipeline.

Steps:
  1. download (cached) 5y daily prices for the S&P 500
  2. Engle-Granger cointegration screen across all pairs
  3. cointegration heatmap of the top-20 pairs
  4. for the top-N pairs: OLS spread, OU half-life, static + Kalman hedge ratio
  5. z-score signals (entry/exit/stop) with a 60d vol regime filter
  6. vectorised backtest with transaction costs, static vs Kalman
  7. walk-forward optimisation of the entry-z threshold
  8. single-asset z-score + Bollinger baseline
  9. plots + a static-vs-Kalman summary table

Usage:
    python run.py                 # full S&P 500 (slow first run)
    python run.py --max-tickers 60 --min-corr 0.6   # faster
    python run.py --refresh       # force a fresh download
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src import universe, data, cointegration, spread as sp, kalman, signals, \
    regime, backtest, walkforward, single_asset, plots


def parse_args():
    p = argparse.ArgumentParser(description="Mean reversion pipeline")
    p.add_argument("--max-tickers", type=int, default=None,
                   help="cap universe size (default: full S&P 500)")
    p.add_argument("--min-corr", type=float, default=0.5,
                   help="correlation pre-filter for the coint screen")
    p.add_argument("--top-n", type=int, default=config.TOP_N_PAIRS)
    p.add_argument("--hl-max", type=float, default=config.HL_MAX,
                   help="keep only pairs with OU half-life <= this (days); "
                        "the win/loss study's top improvement. 0 disables.")
    p.add_argument("--refresh", action="store_true",
                   help="force a fresh price download")
    return p.parse_args()


def main():
    args = parse_args()
    pd.set_option("display.width", 140)
    np.random.seed(config.SEED)

    # 1. universe + prices ---------------------------------------------------
    tickers = universe.get_sp500_tickers()
    if args.max_tickers:
        tickers = tickers[:args.max_tickers]
    print(f"[run] universe: {len(tickers)} tickers")

    prices = data.download_prices(tickers, force=args.refresh)
    prices = data.clean_prices(prices)
    print(f"[run] usable price panel: {prices.shape[1]} tickers x "
          f"{prices.shape[0]} days  ({prices.index[0].date()} -> "
          f"{prices.index[-1].date()})")

    # 2. cointegration screen ------------------------------------------------
    pairs = cointegration.screen_pairs(prices, min_corr=args.min_corr)

    # 2b. half-life quality filter (win/loss study: trade only fast reverters)
    if args.hl_max and not pairs.empty:
        hl = pairs.apply(
            lambda r: sp.half_life(sp.static_spread(prices[r["s1"]],
                                                    prices[r["s2"]])[0]), axis=1)
        keep = (hl > 0) & (hl <= args.hl_max)
        print(f"[run] half-life filter <= {args.hl_max}d: kept {keep.sum()} of "
              f"{len(pairs)} pairs")
        pairs = pairs.loc[keep].reset_index(drop=True)
    if pairs.empty:
        print("[run] no cointegrated pairs found; try lowering --min-corr.")
        return
    pairs.to_csv(os.path.join(config.OUTPUT_DIR, "cointegrated_pairs.csv"),
                 index=False)
    print("\n[run] top cointegrated pairs:")
    print(pairs.head(args.top_n).to_string(index=False))

    # 3. heatmap of the names involved in the top-20 pairs -------------------
    top_pairs = pairs.head(config.HEATMAP_TOP)
    names = list(pd.unique(top_pairs[["s1", "s2"]].values.ravel()))[:20]
    pmatrix = cointegration.cointegration_matrix(prices, names)
    plots.cointegration_heatmap(pmatrix)

    # 4-9. per-pair modelling, backtest, plots -------------------------------
    summary_rows = []
    half_lives = {}
    for rank, row in pairs.head(args.top_n).iterrows():
        s1, s2 = row["s1"], row["s2"]
        pair = f"{s1}-{s2}"
        a, b = prices[s1], prices[s2]

        # static OLS spread + OU half-life
        spread_s, alpha, beta = sp.static_spread(a, b)
        hl = sp.half_life(spread_s)
        half_lives[pair] = hl
        z_static = sp.rolling_zscore(spread_s, config.ZSCORE_WINDOW)

        # Kalman dynamic hedge ratio. Same rolling-z-score signal as the static
        # case so the comparison isolates the effect of the time-varying beta.
        kf = kalman.kalman_hedge(a, b)
        k_beta, spread_k = kf["beta"], kf["spread"]
        z_kalman = sp.rolling_zscore(spread_k, config.ZSCORE_WINDOW)
        z_kalman.iloc[:config.ZSCORE_WINDOW] = np.nan  # let the filter converge

        # regime filter from the (static) spread volatility
        tradable = regime.tradable_mask(spread_s)

        # signals + backtests
        pos_static = signals.generate_positions(z_static, tradable=tradable)
        pos_kalman = signals.generate_positions(z_kalman, tradable=tradable)
        bt_static = backtest.run_backtest(a, b, pos_static, beta)
        bt_kalman = backtest.run_backtest(a, b, pos_kalman, k_beta)
        perf_static = backtest.performance(bt_static)
        perf_kalman = backtest.performance(bt_kalman)

        # walk-forward (static beta) for the headline pair
        wf_equity = None
        if rank == 0:
            wf_bt, wf_log = walkforward.walk_forward(a, b, beta)
            wf_equity = wf_bt["equity"]
            wf_perf = backtest.performance(wf_bt)
            print(f"\n[run] walk-forward folds for {pair}:")
            print(pd.DataFrame(wf_log).to_string(index=False))
            print(f"[run] walk-forward OOS: sharpe={wf_perf['sharpe']:.2f} "
                  f"total_return={wf_perf['total_return']:.1%}")

        # plots for the headline pair (avoid flooding outputs)
        if rank < 3:
            plots.spread_and_signals(spread_s, z_static, pos_static, pair)
            plots.hedge_ratio_comparison(beta, k_beta, pair)
            curves = {"static OLS": bt_static["equity"],
                      "Kalman": bt_kalman["equity"]}
            if wf_equity is not None:
                curves["walk-forward OOS"] = wf_equity
            plots.equity_curves(curves, pair)

        summary_rows.append({
            "pair": pair, "pvalue": round(row["pvalue"], 4),
            "half_life_d": round(hl, 1) if np.isfinite(hl) else np.inf,
            "static_beta": round(beta, 3),
            "static_sharpe": round(perf_static["sharpe"], 2),
            "static_ret": round(perf_static["total_return"], 3),
            "static_mdd": round(perf_static["max_drawdown"], 3),
            "static_trades": perf_static["n_trades"],
            "static_win": round(perf_static["win_rate"], 2),
            "kalman_sharpe": round(perf_kalman["sharpe"], 2),
            "kalman_ret": round(perf_kalman["total_return"], 3),
            "kalman_mdd": round(perf_kalman["max_drawdown"], 3),
            "kalman_trades": perf_kalman["n_trades"],
            "kalman_win": round(perf_kalman["win_rate"], 2),
        })

    plots.half_life_chart(half_lives)

    # summary table
    summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(config.OUTPUT_DIR, "summary_static_vs_kalman.csv")
    summary.to_csv(summary_path, index=False)
    print("\n" + "=" * 100)
    print("STATIC OLS vs KALMAN  — per-pair performance")
    print("=" * 100)
    print(summary.to_string(index=False))
    print(f"\n[run] summary saved -> {summary_path}")

    avg = summary[["static_sharpe", "kalman_sharpe", "static_ret",
                   "kalman_ret", "static_win", "kalman_win"]].mean()
    print("\n[run] averages across pairs:")
    print(avg.round(3).to_string())

    # single-asset baseline on the most cointegrated pair's leg A ------------
    leg = pairs.iloc[0]["s1"]
    price = prices[leg]
    z_pos = single_asset.zscore_positions(price)
    z_bt = single_asset.backtest_single(price, z_pos)
    boll_pos, bands = single_asset.bollinger_positions(price)
    boll_bt = single_asset.backtest_single(price, boll_pos)
    plots.bollinger_chart(bands, boll_pos, leg)
    plots.equity_curves({"z-score": z_bt["equity"], "Bollinger": boll_bt["equity"]},
                        f"{leg}_single_asset")
    print(f"\n[run] single-asset baseline ({leg}):")
    print("  z-score :", {k: round(v, 3) for k, v in
                          single_asset.performance_single(z_bt).items()})
    print("  bollinger:", {k: round(v, 3) for k, v in
                           single_asset.performance_single(boll_bt).items()})

    print(f"\n[run] done. Figures + tables in {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
