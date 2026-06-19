"""Single-asset mean reversion: rolling z-score and Bollinger Bands.

These are the simpler cousins of the pairs strategy and serve as a baseline.
Both trade one price series; PnL is just the asset's return times the lagged
position, net of transaction costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.backtest import _max_drawdown, _per_trade_returns


def zscore_positions(price: pd.Series, window: int = config.ZSCORE_WINDOW,
                     entry_z: float = config.ENTRY_Z,
                     exit_z: float = config.EXIT_Z) -> pd.Series:
    """Symmetric z-score reversion: short when z>entry, long when z<-entry,
    exit when |z| falls back inside ``exit_z`` (a band around the mean). With
    exit_z=0 this collapses to the Bollinger rule; the default 0.5 exits a
    little earlier, so the two single-asset variants stay distinct."""
    mu = price.rolling(window).mean()
    sd = price.rolling(window).std()
    z = (price - mu) / sd

    pos = np.zeros(len(price))
    state = 0
    zv = z.values
    for t in range(len(zv)):
        if np.isnan(zv[t]):
            state = 0
        elif state == 0:
            if zv[t] > entry_z:
                state = -1
            elif zv[t] < -entry_z:
                state = 1
        elif state == 1 and zv[t] >= -exit_z:
            state = 0
        elif state == -1 and zv[t] <= exit_z:
            state = 0
        pos[t] = state
    return pd.Series(pos, index=price.index, name="position")


def bollinger_positions(price: pd.Series, window: int = config.ZSCORE_WINDOW,
                        k: float = config.BOLLINGER_K) -> tuple[pd.Series, pd.DataFrame]:
    """Bollinger reversion: long at/below lower band, short at/above upper band,
    exit on cross back through the middle band. Returns (position, bands)."""
    mid = price.rolling(window).mean()
    sd = price.rolling(window).std()
    upper = mid + k * sd
    lower = mid - k * sd

    pos = np.zeros(len(price))
    state = 0
    p, u, l, m = price.values, upper.values, lower.values, mid.values
    for t in range(len(p)):
        if np.isnan(u[t]):
            state = 0
        elif state == 0:
            if p[t] <= l[t]:
                state = 1
            elif p[t] >= u[t]:
                state = -1
        elif state == 1 and p[t] >= m[t]:
            state = 0
        elif state == -1 and p[t] <= m[t]:
            state = 0
        pos[t] = state

    bands = pd.DataFrame({"price": price, "mid": mid, "upper": upper,
                          "lower": lower})
    return pd.Series(pos, index=price.index, name="position"), bands


def backtest_single(price: pd.Series, position: pd.Series,
                    txn_cost: float = config.TXN_COST) -> pd.DataFrame:
    """Returns-based backtest for a single asset position."""
    ret = price.pct_change().fillna(0.0)
    pos_lag = position.shift(1).fillna(0)
    gross_ret = pos_lag * ret
    turnover = position.diff().abs().fillna(position.abs())
    cost = txn_cost * turnover
    net_ret = gross_ret - cost
    equity = (1.0 + net_ret).cumprod()
    return pd.DataFrame({"position": position, "net_ret": net_ret,
                         "equity": equity})


def performance_single(bt: pd.DataFrame) -> dict:
    net = bt["net_ret"]
    ann = config.ANNUALISATION
    sharpe = float(net.mean() / net.std() * np.sqrt(ann)) if net.std() > 0 else 0.0
    trades = _per_trade_returns(bt.assign(position=bt["position"]))
    return {
        "total_return": float(bt["equity"].iloc[-1] - 1.0),
        "sharpe": sharpe,
        "max_drawdown": _max_drawdown(bt["equity"]),
        "n_trades": len(trades),
        "win_rate": float(np.mean([t > 0 for t in trades])) if trades else 0.0,
    }
