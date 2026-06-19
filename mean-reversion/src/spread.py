"""Spread construction, static hedge ratio, and OU half-life.

The spread is the residual of an OLS regression of asset A on asset B:
    A_t = alpha + beta * B_t + spread_t
where ``beta`` is the static hedge ratio. Half-life of mean reversion is
estimated by fitting a discrete Ornstein-Uhlenbeck process to the spread.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def ols_hedge_ratio(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Regress A on B; return (alpha, beta)."""
    x = sm.add_constant(b.values)
    model = sm.OLS(a.values, x).fit()
    alpha, beta = model.params[0], model.params[1]
    return float(alpha), float(beta)


def static_spread(a: pd.Series, b: pd.Series) -> tuple[pd.Series, float, float]:
    """Return (spread, alpha, beta) using a single full-sample OLS fit."""
    alpha, beta = ols_hedge_ratio(a, b)
    spread = a - (alpha + beta * b)
    spread.name = "spread"
    return spread, alpha, beta


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    """Rolling-window z-score of the spread (avoids look-ahead bias)."""
    mu = spread.rolling(window).mean()
    sd = spread.rolling(window).std()
    z = (spread - mu) / sd
    z.name = "zscore"
    return z


def static_zscore(spread: pd.Series) -> pd.Series:
    """Full-sample z-score (used when a stationary level is assumed)."""
    z = (spread - spread.mean()) / spread.std()
    z.name = "zscore"
    return z


def half_life(spread: pd.Series) -> float:
    """Estimate OU half-life of mean reversion (in trading days).

    Fit  d(spread)_t = theta * spread_{t-1} + c + eps  by OLS; the AR speed is
    ``theta`` (negative for a mean-reverting series) and the half-life is
    -ln(2) / theta.
    """
    s = spread.dropna()
    lag = s.shift(1)
    delta = s - lag
    df = pd.concat([delta, lag], axis=1).dropna()
    df.columns = ["delta", "lag"]
    x = sm.add_constant(df["lag"].values)
    model = sm.OLS(df["delta"].values, x).fit()
    theta = model.params[1]
    if theta >= 0:  # not mean reverting
        return float("inf")
    return float(-np.log(2) / theta)
