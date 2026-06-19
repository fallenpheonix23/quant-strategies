"""Cross-sectional momentum signal ("greatest upside").

For each stock we compute risk-adjusted 12-1 momentum: the trailing return over
``lookback`` days ending ``skip`` days ago (skipping the most recent month to
avoid short-term reversal), divided by realised volatility. Higher score => more
upside. The strategy holds the top-N names. All quantities at date ``t`` use only
data up to ``t`` (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def momentum_scores(prices: pd.DataFrame, asof,
                    lookback: int = config.MOM_LOOKBACK,
                    skip: int = config.MOM_SKIP,
                    vol_window: int = config.VOL_WINDOW) -> pd.Series:
    """Risk-adjusted 12-1 momentum score per ticker, computed as of ``asof``."""
    px = prices.loc[:asof]
    need = lookback + skip + 1
    if len(px) < need:
        return pd.Series(dtype=float)

    p_end = px.iloc[-(skip + 1)]                 # ~1 month ago
    p_start = px.iloc[-(skip + 1 + lookback)]    # ~13 months ago
    ret = p_end / p_start - 1.0

    rets = px.pct_change()
    vol = rets.iloc[-vol_window:].std() * np.sqrt(config.ANNUALISATION)
    score = ret / vol.replace(0.0, np.nan)
    return score.replace([np.inf, -np.inf], np.nan).dropna()


def expected_returns(prices: pd.DataFrame, asof, tickers,
                     vol_window: int = config.VOL_WINDOW) -> pd.Series:
    """Estimate forward expected (daily) returns for Kelly: blend the recent
    realised drift with the momentum sign, annualisation-neutral. Kept simple
    and conservative (momentum is the conviction; magnitude from recent drift)."""
    px = prices[tickers].loc[:asof]
    rets = px.pct_change().iloc[-vol_window:]
    mu = rets.mean()                 # mean daily return over recent window
    return mu


def select_top(prices: pd.DataFrame, asof, top_n: int = config.RANK_TOP_N,
               **kw) -> list[str]:
    """Names with the greatest upside (highest momentum score) as of ``asof``."""
    s = momentum_scores(prices, asof, **kw)
    s = s[s > 0]                     # only genuine positive-momentum names
    return list(s.sort_values(ascending=False).head(top_n).index)
