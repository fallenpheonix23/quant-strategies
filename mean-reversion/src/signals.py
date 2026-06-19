"""Z-score signal generation with entry / exit / stop-loss hysteresis.

A position on the *spread* is +1 (long spread: long A, short beta*B), -1 (short
spread), or 0 (flat). The rules:
    * enter short when  z >  entry_z   (spread rich, expect it to fall)
    * enter long  when  z < -entry_z   (spread cheap, expect it to rise)
    * exit to flat when |z| < exit_z    (reverted to the mean)
    * stop out when    |z| > stop_z     (thesis broken, cut the loss)
Position state is path-dependent, so it is built with a single forward pass;
the PnL that consumes it (see backtest.py) is fully vectorised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def generate_positions(zscore: pd.Series,
                       entry_z: float = config.ENTRY_Z,
                       exit_z: float = config.EXIT_Z,
                       stop_z: float = config.STOP_Z,
                       tradable: pd.Series | None = None,
                       max_hold: int | None = None) -> pd.Series:
    """Map a z-score series to a {-1, 0, +1} spread position.

    ``tradable`` is an optional boolean mask (the regime filter): when False we
    open no new positions and flatten any existing one.
    ``max_hold`` is an optional time stop: force-exit a position that has been
    open for more than this many days (a trade that won't revert is a broken
    thesis).
    """
    z = zscore.values
    n = len(z)
    pos = np.zeros(n)
    if tradable is not None:
        allow = tradable.reindex(zscore.index).fillna(False).values
    else:
        allow = np.ones(n, dtype=bool)

    state = 0
    held = 0
    for t in range(n):
        zt = z[t]
        if np.isnan(zt):
            pos[t] = 0
            state = 0
            held = 0
            continue

        if not allow[t]:
            state = 0  # regime off: stay/flatten
        elif state == 0:
            if zt > entry_z:
                state = -1
            elif zt < -entry_z:
                state = 1
        elif state == 1:        # currently long the spread
            if zt < -stop_z or zt >= -exit_z or \
                    (max_hold is not None and held >= max_hold):
                state = 0
        elif state == -1:       # currently short the spread
            if zt > stop_z or zt <= exit_z or \
                    (max_hold is not None and held >= max_hold):
                state = 0
        held = held + 1 if state != 0 else 0
        pos[t] = state

    return pd.Series(pos, index=zscore.index, name="position")


def trade_count(position: pd.Series) -> int:
    """Number of round-trip entries (transitions from flat into a position)."""
    p = position.fillna(0).values
    prev = np.concatenate([[0], p[:-1]])
    entries = ((prev == 0) & (p != 0)).sum()
    return int(entries)
