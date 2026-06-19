"""Volatility regime filter.

Mean reversion decays in turbulent, trending markets. We compute rolling
realised volatility of the spread (or a price series) and only allow trading
when that vol sits below its historical 80th percentile.
"""
from __future__ import annotations

import pandas as pd

import config


def realised_vol(series: pd.Series, window: int = config.VOL_WINDOW) -> pd.Series:
    """Rolling realised volatility of daily changes (annualised)."""
    rets = series.diff()
    vol = rets.rolling(window).std() * (config.ANNUALISATION ** 0.5)
    vol.name = "vol"
    return vol


def tradable_mask(series: pd.Series, window: int = config.VOL_WINDOW,
                  pctile: float = config.VOL_PCTILE) -> pd.Series:
    """Boolean mask: True when realised vol is below its ``pctile`` quantile.

    The threshold uses an expanding-history quantile so the decision at time t
    only relies on information available up to t (no look-ahead).
    """
    vol = realised_vol(series, window)
    # expanding quantile threshold, shifted so today is judged against the past
    thresh = vol.expanding(min_periods=window).quantile(pctile).shift(1)
    mask = vol <= thresh
    mask = mask.fillna(False)
    mask.name = "tradable"
    return mask
