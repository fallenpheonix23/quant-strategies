"""Walk-forward optimisation of the entry z-score threshold.

We roll a train/test window across the spread. On each training block we pick
the entry-z that maximises in-sample Sharpe, then apply it to the immediately
following out-of-sample block. Stitching the OOS blocks gives an honest,
non-overfit equity curve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.signals import generate_positions
from src.spread import rolling_zscore
from src.backtest import run_backtest, performance


def _sharpe(a, b, zscore, entry_z, beta):
    pos = generate_positions(zscore, entry_z=entry_z)
    bt = run_backtest(a, b, pos, beta)
    return performance(bt)["sharpe"], pos


def walk_forward(a: pd.Series, b: pd.Series, beta,
                 z_window: int = config.ZSCORE_WINDOW,
                 train: int = config.WF_TRAIN, test: int = config.WF_TEST,
                 z_grid=None) -> tuple[pd.DataFrame, list[dict]]:
    """Run walk-forward; return (stitched OOS backtest, per-fold log)."""
    z_grid = z_grid or config.WF_Z_GRID
    spread = a - (beta if np.isscalar(beta) else beta) * b
    if isinstance(spread, pd.Series):
        zscore = rolling_zscore(spread, z_window)
    idx = a.index
    n = len(idx)

    oos_positions = pd.Series(0.0, index=idx)
    log = []
    start = train
    while start + test <= n:
        tr = slice(start - train, start)
        te = slice(start, start + test)
        tr_idx, te_idx = idx[tr], idx[te]

        # choose best entry-z on the training block
        best_z, best_sharpe = z_grid[0], -np.inf
        for ez in z_grid:
            s, _ = _sharpe(a.loc[tr_idx], b.loc[tr_idx],
                           zscore.loc[tr_idx], ez,
                           beta if np.isscalar(beta) else beta.loc[tr_idx])
            if s > best_sharpe:
                best_sharpe, best_z = s, ez

        # apply to the test block
        pos_te = generate_positions(zscore.loc[te_idx], entry_z=best_z)
        oos_positions.loc[te_idx] = pos_te.values
        log.append({"train_end": str(tr_idx[-1].date()),
                    "test_end": str(te_idx[-1].date()),
                    "best_entry_z": best_z,
                    "train_sharpe": round(best_sharpe, 2)})
        start += test

    bt = run_backtest(a, b, oos_positions, beta)
    return bt, log
