"""Kelly capital allocation (half-Kelly, long-only).

The multivariate Kelly criterion for log-growth optimality gives weights
    f* = Sigma^{-1} mu
where mu is the vector of expected (per-period) excess returns and Sigma their
covariance. Full Kelly is famously aggressive, so we use half-Kelly. We then
project to a long-only, diversified, fully-invested-or-less book:
  * clip negative weights to zero (long-only),
  * cap any single name at MAX_WEIGHT,
  * cap gross exposure at MAX_GROSS (hold cash if Kelly wants <100% invested).
Covariance is shrunk toward its diagonal for stability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _shrink_cov(cov: np.ndarray, lam: float) -> np.ndarray:
    """Ledoit-style shrinkage toward the diagonal (variances)."""
    diag = np.diag(np.diag(cov))
    return (1 - lam) * cov + lam * diag


def kelly_weights(prices: pd.DataFrame, asof, tickers,
                  mu: pd.Series | None = None,
                  fraction: float = config.KELLY_FRACTION,
                  cov_lookback: int = config.COV_LOOKBACK,
                  shrinkage: float = config.SHRINKAGE,
                  max_weight: float = config.MAX_WEIGHT,
                  max_gross: float = config.MAX_GROSS) -> pd.Series:
    """Return long-only half-Kelly weights for ``tickers`` as of ``asof``."""
    tickers = list(tickers)
    if not tickers:
        return pd.Series(dtype=float)

    rets = prices[tickers].loc[:asof].pct_change().iloc[-cov_lookback:].dropna()
    if len(rets) < max(20, len(tickers)):
        # too little data for a stable covariance: fall back to equal weight
        w = pd.Series(1.0 / len(tickers), index=tickers)
        return w * max_gross

    if mu is None:
        mu = rets.mean()
    mu = mu.reindex(tickers).fillna(0.0).values

    cov = _shrink_cov(rets.cov().values, shrinkage)
    try:
        inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(cov)

    f = fraction * (inv @ mu)            # half-Kelly raw weights
    f = np.clip(f, 0.0, None)            # long-only
    w = pd.Series(f, index=tickers)

    if w.sum() <= 0:
        return pd.Series(0.0, index=tickers)   # no positive-edge allocation

    # cap single-name weight, then cap gross exposure
    w = w.clip(upper=max_weight)
    gross = w.sum()
    if gross > max_gross:
        w = w * (max_gross / gross)
    return w
