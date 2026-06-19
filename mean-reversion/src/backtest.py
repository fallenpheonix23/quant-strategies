"""Vectorised backtest engine for a pairs (spread) strategy.

Given a position series on the spread and the two price legs, we compute daily
dollar PnL of holding 1 share of A against ``beta`` shares of B, normalise by
gross exposure to get strategy returns, deduct transaction costs on turnover,
and report the standard performance stats.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def run_backtest(a: pd.Series, b: pd.Series, position: pd.Series,
                 beta, txn_cost: float = config.TXN_COST) -> pd.DataFrame:
    """Backtest a spread position.

    Parameters
    ----------
    a, b : price legs (asset A, asset B), aligned.
    position : {-1,0,+1} spread position (already lagged-safe; we shift it here
        so today's return uses yesterday's position -> no look-ahead).
    beta : hedge ratio. Scalar (static) or a Series (dynamic/Kalman).

    Returns a frame with columns [position, gross_ret, cost, net_ret, equity].
    """
    a, b, position = a.align(b, join="inner")[0], b, position
    idx = a.index
    if np.isscalar(beta):
        beta = pd.Series(float(beta), index=idx)
    beta = beta.reindex(idx).ffill()
    position = position.reindex(idx).fillna(0)

    dA = a.diff()
    dB = b.diff()
    pos_lag = position.shift(1).fillna(0)
    beta_lag = beta.shift(1).ffill()

    # dollar PnL of long 1*A, short beta*B; normalise by gross dollar exposure
    pnl = pos_lag * (dA - beta_lag * dB)
    gross = (a.abs() + beta.abs() * b.abs()).shift(1)
    gross_ret = (pnl / gross).fillna(0.0)

    # cost charged on position turnover (both legs captured via normalisation)
    turnover = position.diff().abs().fillna(position.abs())
    cost = txn_cost * turnover

    net_ret = gross_ret - cost
    equity = (1.0 + net_ret).cumprod()

    out = pd.DataFrame({
        "position": position,
        "gross_ret": gross_ret,
        "cost": cost,
        "net_ret": net_ret,
        "equity": equity,
    }, index=idx)
    return out


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def _per_trade_returns(bt: pd.DataFrame) -> list[float]:
    """Sum net returns within each round-trip holding period."""
    pos = bt["position"].values
    ret = bt["net_ret"].values
    trades, cur, in_trade = [], 0.0, False
    for t in range(len(pos)):
        if pos[t] != 0:
            cur += ret[t]
            in_trade = True
        elif in_trade:           # just closed
            trades.append(cur)
            cur, in_trade = 0.0, False
    if in_trade:
        trades.append(cur)
    return trades


def performance(bt: pd.DataFrame) -> dict:
    """Compute summary statistics from a backtest frame."""
    net = bt["net_ret"]
    ann = config.ANNUALISATION
    total_ret = float(bt["equity"].iloc[-1] - 1.0)
    n_years = max(len(net) / ann, 1e-9)
    cagr = float(bt["equity"].iloc[-1] ** (1 / n_years) - 1.0)
    vol = float(net.std() * np.sqrt(ann))
    sharpe = float(net.mean() / net.std() * np.sqrt(ann)) if net.std() > 0 else 0.0
    mdd = _max_drawdown(bt["equity"])
    trades = _per_trade_returns(bt)
    n_trades = len(trades)
    win_rate = float(np.mean([t > 0 for t in trades])) if trades else 0.0
    return {
        "total_return": total_ret,
        "cagr": cagr,
        "ann_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "n_trades": n_trades,
        "win_rate": win_rate,
    }
