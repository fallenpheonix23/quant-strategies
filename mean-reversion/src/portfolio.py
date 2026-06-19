"""Portfolio-level backtest metrics.

Combines the top-N cointegrated pairs into one equal-weight, daily-rebalanced
book and reports the standard performance statistics, plus market alpha/beta
from a regression of strategy returns on a benchmark (SPY).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config
from src import spread as sp, kalman, signals, regime, backtest


def pair_returns(a: pd.Series, b: pd.Series, hedge: str = "static",
                 max_hold: int | None = None,
                 stop_z: float = config.STOP_Z) -> pd.Series:
    """Daily net return series for one pair (static or Kalman hedge).

    ``max_hold`` adds a time stop; ``stop_z`` overrides the stop-loss level.
    """
    spread_s, alpha, beta = sp.static_spread(a, b)
    tradable = regime.tradable_mask(spread_s)
    if hedge == "static":
        z = sp.rolling_zscore(spread_s, config.ZSCORE_WINDOW)
        pos = signals.generate_positions(z, stop_z=stop_z, tradable=tradable,
                                         max_hold=max_hold)
        bt = backtest.run_backtest(a, b, pos, beta)
    elif hedge == "kalman":
        kf = kalman.kalman_hedge(a, b)
        z = sp.rolling_zscore(kf["spread"], config.ZSCORE_WINDOW)
        z.iloc[:config.ZSCORE_WINDOW] = np.nan
        pos = signals.generate_positions(z, stop_z=stop_z, tradable=tradable,
                                         max_hold=max_hold)
        bt = backtest.run_backtest(a, b, pos, kf["beta"])
    else:
        raise ValueError(hedge)
    return bt["net_ret"].rename(f"{a.name}-{b.name}")


def portfolio_returns(prices: pd.DataFrame, pairs: pd.DataFrame,
                      top_n: int = config.TOP_N_PAIRS,
                      hedge: str = "static", max_hold: int | None = None,
                      stop_z: float = config.STOP_Z,
                      hl_max: float | None = None) -> pd.Series:
    """Equal-weight, daily-rebalanced portfolio of the top-N pairs.

    ``hl_max`` keeps only pairs whose OU half-life is finite and <= hl_max
    (a mean-reversion-speed quality filter), then takes the top-N survivors.
    """
    cols = []
    for _, row in pairs.iterrows():
        if len(cols) >= top_n:
            break
        a, b = prices[row["s1"]], prices[row["s2"]]
        if hl_max is not None:
            hl = sp.half_life(sp.static_spread(a, b)[0])
            if not (0 < hl <= hl_max):
                continue
        cols.append(pair_returns(a, b, hedge, max_hold=max_hold, stop_z=stop_z))
    mat = pd.concat(cols, axis=1)
    port = mat.mean(axis=1)          # equal weight across pairs each day
    port.name = f"portfolio_{hedge}"
    return port


def alpha_beta(returns: pd.Series, market: pd.Series, rf: float = 0.0,
               ann: int = config.ANNUALISATION) -> dict:
    """Regress (strategy - rf) on (market - rf); annualise alpha.

    ``rf`` is a per-bar risk-free rate (default 0); ``ann`` is bars per year
    (252 daily, ~1638 for hourly US equities). Returns alpha (annualised),
    beta, and regression R^2.
    """
    mkt_ret = market.pct_change()
    df = pd.concat([returns, mkt_ret], axis=1).dropna()
    df.columns = ["strat", "mkt"]
    y = df["strat"] - rf
    x = sm.add_constant(df["mkt"] - rf)
    model = sm.OLS(y, x).fit()
    return {
        "alpha_daily": float(model.params.iloc[0]),
        "alpha_annual": float(model.params.iloc[0] * ann),
        "beta": float(model.params.iloc[1]),
        "r_squared": float(model.rsquared),
    }


def metrics(returns: pd.Series, market: pd.Series | None = None,
            rf: float = 0.0, ann: int = config.ANNUALISATION) -> dict:
    """Full metric set: returns, vol, Sharpe, drawdown, and (if a benchmark is
    given) market alpha/beta. ``ann`` = bars per year (252 daily; ~1638 hourly)."""
    r = returns.dropna()
    n_days = len(r)
    n_years = n_days / ann
    equity = (1.0 + r).cumprod()

    total_return = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (1 / n_years) - 1.0)
    daily_std = float(r.std())
    ann_vol = float(daily_std * np.sqrt(ann))
    mean_daily = float(r.mean())
    sharpe = float((mean_daily - rf) / daily_std * np.sqrt(ann)) if daily_std else 0.0
    peak = equity.cummax()
    max_dd = float((equity / peak - 1.0).min())

    out = {
        "period_start": str(r.index[0].date()),
        "period_end": str(r.index[-1].date()),
        "years": round(n_years, 2),
        "total_return": total_return,
        "annualised_return_cagr": cagr,
        "ann_volatility": ann_vol,
        "daily_std": daily_std,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }
    if market is not None:
        out.update(alpha_beta(returns, market, rf, ann))
    return out
