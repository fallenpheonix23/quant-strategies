"""Pair selection via the Engle-Granger cointegration test.

Screens every unique pair in the universe. For 500 names that is ~125k tests,
so we (optionally) pre-filter on price correlation to cut the search space,
then run statsmodels' Engle-Granger test and keep pairs below the p-value cut.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

import config


def screen_pairs(prices: pd.DataFrame, pvalue: float = config.COINT_PVALUE,
                 min_corr: float = 0.5, log_every: int = 2000,
                 sectors: dict[str, str] | None = None) -> pd.DataFrame:
    """Test all pairs for cointegration.

    Parameters
    ----------
    prices : (dates x tickers) adjusted closes, no NaNs.
    pvalue : keep pairs with Engle-Granger p-value below this.
    min_corr : skip pairs whose price correlation is below this (speed filter;
        cointegrated series are almost always strongly correlated). Set to 0 to
        test literally every pair.
    sectors : optional ticker->GICS sector map. When given, only same-sector
        pairs are tested (economically-linked pairs cointegrate more durably,
        and it shrinks the search ~10x).

    Returns a frame sorted by p-value with columns [s1, s2, pvalue, corr,
    (sector)].
    """
    tickers = list(prices.columns)
    corr = prices.corr()
    results = []
    pairs = list(itertools.combinations(tickers, 2))
    total = len(pairs)
    print(f"[coint] screening {total} pairs (min_corr={min_corr}, "
          f"same_sector={sectors is not None})")

    tested = 0
    for i, (s1, s2) in enumerate(pairs):
        if i and i % log_every == 0:
            print(f"[coint] {i}/{total} examined, {len(results)} kept")
        if sectors is not None:
            sec1, sec2 = sectors.get(s1), sectors.get(s2)
            if sec1 is None or sec1 != sec2:
                continue
        c = corr.at[s1, s2]
        if abs(c) < min_corr:
            continue
        tested += 1
        a = prices[s1].values
        b = prices[s2].values
        try:
            _, pval, _ = coint(a, b)
        except Exception:
            continue
        if pval < pvalue:
            row = {"s1": s1, "s2": s2, "pvalue": float(pval), "corr": float(c)}
            if sectors is not None:
                row["sector"] = sectors.get(s1)
            results.append(row)

    print(f"[coint] ran {tested} tests, kept {len(results)} pairs "
          f"with p<{pvalue}")
    out = pd.DataFrame(results)
    if not out.empty:
        out = out.sort_values("pvalue").reset_index(drop=True)
    return out


def cointegration_matrix(prices: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Symmetric p-value matrix for a small set of tickers (for heatmaps)."""
    n = len(tickers)
    mat = pd.DataFrame(np.ones((n, n)), index=tickers, columns=tickers)
    for s1, s2 in itertools.combinations(tickers, 2):
        try:
            _, pval, _ = coint(prices[s1].values, prices[s2].values)
        except Exception:
            pval = 1.0
        mat.at[s1, s2] = pval
        mat.at[s2, s1] = pval
    for t in tickers:
        mat.at[t, t] = 0.0
    return mat
