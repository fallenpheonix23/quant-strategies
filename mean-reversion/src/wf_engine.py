"""Reusable purged walk-forward engine for pairs portfolios.

Everything that selects pairs (cointegration screen, OLS hedge ratio, OU
half-life) uses only a trailing training window; trades are taken on the next,
unseen window; OOS windows are stitched. Works on any close-price panel (daily
or intraday) with an optional same-sector constraint and an annualisation factor.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

import config
from src import spread as sp, signals, regime, backtest, portfolio


def screen_window(train_px: pd.DataFrame, min_corr: float, pvalue: float,
                  sectors: dict | None = None) -> pd.DataFrame:
    """Cointegration screen on one training window -> [s1,s2,pvalue,half_life]."""
    cols = list(train_px.columns)
    corr = train_px.corr()
    rows = []
    for s1, s2 in itertools.combinations(cols, 2):
        if sectors is not None:
            if sectors.get(s1) is None or sectors.get(s1) != sectors.get(s2):
                continue
        if abs(corr.at[s1, s2]) < min_corr:
            continue
        try:
            _, pval, _ = coint(train_px[s1].values, train_px[s2].values)
        except Exception:
            continue
        if pval < pvalue:
            spread_tr, _, _ = sp.static_spread(train_px[s1], train_px[s2])
            rows.append({"s1": s1, "s2": s2, "pvalue": float(pval),
                         "half_life": sp.half_life(spread_tr)})
    df = pd.DataFrame(rows)
    return df.sort_values("pvalue").reset_index(drop=True) if not df.empty else df


def oos_pair_returns(prices, s1, s2, train_idx, test_idx, warmup,
                     entry_z, exit_z, stop_z, z_window, max_hold,
                     txn_cost=config.TXN_COST):
    """OOS net-return series for one pair over test_idx using train-window beta
    and a warmup tail (so rolling z/regime are valid at the test start)."""
    a_all, b_all = prices[s1], prices[s2]
    _, alpha, beta = sp.static_spread(a_all.loc[train_idx], b_all.loc[train_idx])
    start_pos = prices.index.get_loc(test_idx[0])
    ext = prices.index[max(0, start_pos - warmup): start_pos + len(test_idx)]
    a, b = a_all.loc[ext], b_all.loc[ext]
    spread = a - (alpha + beta * b)
    z = sp.rolling_zscore(spread, z_window)
    tradable = regime.tradable_mask(spread)
    pos = signals.generate_positions(z, entry_z, exit_z, stop_z,
                                     tradable=tradable, max_hold=max_hold)
    bt = backtest.run_backtest(a, b, pos, beta, txn_cost=txn_cost)
    return bt["net_ret"].reindex(test_idx).fillna(0.0)


def build_windows(prices, train, test, min_corr, pvalue, sectors):
    """Screen each trailing TRAIN block once (reused across param variants)."""
    idx = prices.index
    n = len(idx)
    windows, screens = [], []
    start = train
    while start + test <= n:
        train_idx = idx[start - train: start]
        test_idx = idx[start: start + test]
        windows.append((train_idx, test_idx))
        screens.append(screen_window(prices.loc[train_idx], min_corr, pvalue,
                                     sectors))
        start += test
    return windows, screens


def stitch_oos(prices, windows, screens, top_n, hl_max,
               entry_z=config.ENTRY_Z, exit_z=config.EXIT_Z,
               stop_z=config.STOP_Z, z_window=config.ZSCORE_WINDOW,
               max_hold=None, warmup=None, txn_cost=config.TXN_COST) -> pd.Series:
    """Stitch OOS returns selecting top_n pairs/window (optional hl filter)."""
    if warmup is None:
        warmup = max(config.VOL_WINDOW, z_window) + 5
    parts = []
    for (train_idx, test_idx), cand in zip(windows, screens):
        if cand.empty:
            continue
        sel = cand
        if hl_max is not None:
            sel = sel[(sel["half_life"] > 0) & (sel["half_life"] <= hl_max)]
        sel = sel.head(top_n)
        if sel.empty:
            continue
        cols = [oos_pair_returns(prices, r["s1"], r["s2"], train_idx, test_idx,
                                 warmup, entry_z, exit_z, stop_z, z_window,
                                 max_hold, txn_cost) for _, r in sel.iterrows()]
        parts.append(pd.concat(cols, axis=1).mean(axis=1))
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts).sort_index()
