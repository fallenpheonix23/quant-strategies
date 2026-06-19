"""Per-trade extraction with features, for win/loss analysis.

Runs the static pairs strategy on a set of pairs and records, for every
round-trip trade, the features available at/over the trade plus its realised
P&L. This is the dataset the win/loss study consumes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src import spread as sp, signals, regime, backtest


def _classify_exit(z_exit: float, regime_off: bool,
                   exit_z: float, stop_z: float) -> str:
    """Why did the trade close?"""
    if regime_off:
        return "regime"
    if abs(z_exit) >= stop_z - 0.25:
        return "stop"
    if abs(z_exit) <= exit_z + 0.25:
        return "revert"
    return "other"


def extract_trades(a: pd.Series, b: pd.Series, pair: str,
                   pvalue: float, corr: float,
                   entry_z: float = config.ENTRY_Z,
                   exit_z: float = config.EXIT_Z,
                   stop_z: float = config.STOP_Z,
                   max_hold: int | None = None,
                   hl_max: float | None = None) -> list[dict]:
    """Return a list of trade records for one pair.

    ``max_hold`` (time stop in days) and ``hl_max`` (skip pairs whose half-life
    exceeds this) are optional improvements; defaults reproduce the base
    strategy.
    """
    spread_s, alpha, beta = sp.static_spread(a, b)
    hl = sp.half_life(spread_s)
    if hl_max is not None and not (0 < hl <= hl_max):
        return []

    z = sp.rolling_zscore(spread_s, config.ZSCORE_WINDOW)
    tradable = regime.tradable_mask(spread_s)
    vol = regime.realised_vol(spread_s)
    vol_pctile = vol.rank(pct=True)
    pos = signals.generate_positions(z, entry_z, exit_z, stop_z,
                                     tradable=tradable, max_hold=max_hold)
    bt = backtest.run_backtest(a, b, pos, beta)
    nr = bt["net_ret"]

    p = pos.values
    zv = z.values
    trd = tradable.reindex(z.index).fillna(False).values
    idx = z.index

    trades = []
    t = 0
    n = len(p)
    while t < n:
        if p[t] != 0 and (t == 0 or p[t - 1] == 0):
            direction = p[t]
            t_entry = t
            # advance to exit (first day position returns to 0 or flips)
            j = t
            while j < n and p[j] == direction:
                j += 1
            t_exit = j  # position is 0 (or different) at j
            seg = slice(t_entry, t_exit)
            zseg = zv[t_entry:t_exit]
            ret = float(nr.iloc[t_entry:min(t_exit + 1, n)].sum())
            hold = t_exit - t_entry
            z_exit = zv[min(t_exit, n - 1)]
            regime_off = (not trd[min(t_exit, n - 1)])
            # adverse excursion: how far |z| pushed beyond entry against us
            entry_zabs = abs(zv[t_entry])
            max_zabs = float(np.nanmax(np.abs(zseg))) if len(zseg) else entry_zabs
            min_zabs = float(np.nanmin(np.abs(zseg))) if len(zseg) else entry_zabs
            trades.append({
                "pair": pair, "pvalue": pvalue, "corr": corr,
                "half_life": hl, "direction": int(direction),
                "entry_date": idx[t_entry], "hold_days": hold,
                "entry_z": entry_zabs, "max_z": max_zabs, "min_z": min_zabs,
                "adverse_z": max_zabs - entry_zabs,
                "entry_vol_pctile": float(vol_pctile.iloc[t_entry])
                if not np.isnan(vol_pctile.iloc[t_entry]) else np.nan,
                "exit_reason": _classify_exit(z_exit, regime_off, exit_z, stop_z),
                "ret": ret, "win": int(ret > 0),
            })
            t = t_exit
        else:
            t += 1
    return trades


def collect_trades(prices: pd.DataFrame, pairs: pd.DataFrame, n_pairs: int,
                   **kwargs) -> pd.DataFrame:
    """Run extract_trades over the top ``n_pairs`` and stack the results."""
    rows = []
    for _, r in pairs.head(n_pairs).iterrows():
        s1, s2 = r["s1"], r["s2"]
        if s1 not in prices.columns or s2 not in prices.columns:
            continue
        rows += extract_trades(prices[s1], prices[s2], f"{s1}-{s2}",
                               r["pvalue"], r["corr"], **kwargs)
    return pd.DataFrame(rows)
