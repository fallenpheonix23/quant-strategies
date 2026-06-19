"""Monthly-rebalanced, Kelly-weighted momentum backtest + metrics.

At each month-end we rank the universe by momentum (using only past data), take
the top-N, size them with half-Kelly, and hold to the next rebalance. Weights
are applied with a one-day lag (no look-ahead); transaction costs are charged on
turnover at each rebalance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config
from src import momentum, kelly


def run_backtest(prices: pd.DataFrame, top_n: int = config.RANK_TOP_N,
                 txn_cost: float = config.TXN_COST,
                 rebalance: str = config.REBALANCE) -> dict:
    """Run the strategy. Returns dict with net_ret, equity, weights, holdings."""
    daily_ret = prices.pct_change().fillna(0.0)
    # month-end rebalance dates that actually exist in the trading calendar
    month_ends = prices.resample(rebalance).last().index
    reb_dates = [prices.index[prices.index.get_indexer([d], method="ffill")[0]]
                 for d in month_ends]
    warmup = config.MOM_LOOKBACK + config.MOM_SKIP + 5
    reb_dates = [d for d in reb_dates
                 if prices.index.get_loc(d) >= warmup]
    reb_dates = sorted(set(reb_dates))

    targets, holdings = {}, []
    for d in reb_dates:
        names = momentum.select_top(prices, d, top_n)
        if names:
            mu = momentum.expected_returns(prices, d, names)
            w = kelly.kelly_weights(prices, d, names, mu=mu)
        else:
            w = pd.Series(dtype=float)
        targets[d] = w
        holdings.append({"date": d, "n_held": int((w > 0).sum()),
                         "gross": float(w.sum())})

    all_names = sorted(set().union(*[set(w.index) for w in targets.values()
                                     if len(w)])) or list(prices.columns[:1])
    W = pd.DataFrame(index=prices.index, columns=all_names, dtype=float)
    for d in reb_dates:
        row = pd.Series(0.0, index=all_names)
        w = targets[d]
        if len(w):
            row[w.index] = w.values
        W.loc[d] = row
    W = W.ffill().fillna(0.0)

    port_ret = (W.shift(1) * daily_ret[all_names]).sum(axis=1)
    turnover = W.diff().abs().sum(axis=1)
    cost = txn_cost * turnover
    net_ret = (port_ret - cost).loc[reb_dates[0]:]
    equity = (1.0 + net_ret).cumprod()

    return {
        "net_ret": net_ret, "equity": equity, "weights": W,
        "turnover": turnover.loc[reb_dates[0]:],
        "holdings": pd.DataFrame(holdings).set_index("date"),
        "targets": targets, "reb_dates": reb_dates,
    }


def _max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1.0).min())


def metrics(net_ret: pd.Series, benchmark: pd.Series | None = None,
            turnover: pd.Series | None = None, rf: float = 0.0) -> dict:
    r = net_ret.dropna()
    ann = config.ANNUALISATION
    n_years = len(r) / ann
    equity = (1.0 + r).cumprod()
    daily_std = float(r.std())
    out = {
        "period_start": str(r.index[0].date()),
        "period_end": str(r.index[-1].date()),
        "years": round(n_years, 2),
        "total_return": float(equity.iloc[-1] - 1.0),
        "cagr": float(equity.iloc[-1] ** (1 / n_years) - 1.0),
        "ann_vol": float(daily_std * np.sqrt(ann)),
        "sharpe": float((r.mean() - rf) / daily_std * np.sqrt(ann)) if daily_std else 0.0,
        "max_drawdown": _max_drawdown(equity),
        "hit_rate_daily": float((r > 0).mean()),
    }
    neg = r[r < 0].std()
    out["sortino"] = float(r.mean() / neg * np.sqrt(ann)) if neg else float("nan")
    out["calmar"] = float(out["cagr"] / abs(out["max_drawdown"])) \
        if out["max_drawdown"] else float("nan")
    if turnover is not None:
        out["ann_turnover"] = float(turnover.sum() / n_years)
    if benchmark is not None:
        bench_ret = benchmark.pct_change()
        df = pd.concat([r, bench_ret], axis=1).dropna()
        df.columns = ["s", "m"]
        model = sm.OLS(df["s"] - rf, sm.add_constant(df["m"] - rf)).fit()
        out["alpha_annual"] = float(model.params.iloc[0] * ann)
        out["beta"] = float(model.params.iloc[1])
        out["r_squared"] = float(model.rsquared)
        # benchmark stats over same window for context
        bequity = (1 + df["m"]).cumprod()
        out["bench_cagr"] = float(bequity.iloc[-1] ** (ann / len(df)) - 1.0)
        out["bench_sharpe"] = float(df["m"].mean() / df["m"].std() * np.sqrt(ann))
    return out
