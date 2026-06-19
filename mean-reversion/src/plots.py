"""All figure generation. Saves PNGs to the outputs directory."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")  # headless / file output
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def _save(fig, name: str) -> str:
    path = os.path.join(config.OUTPUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {path}")
    return path


def cointegration_heatmap(pmatrix: pd.DataFrame, name="cointegration_heatmap.png"):
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(pmatrix.values, cmap="viridis_r", vmin=0, vmax=0.1)
    ax.set_xticks(range(len(pmatrix.columns)))
    ax.set_yticks(range(len(pmatrix.index)))
    ax.set_xticklabels(pmatrix.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(pmatrix.index, fontsize=7)
    ax.set_title("Engle-Granger cointegration p-values "
                 "(yellow = low p = more cointegrated)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="p-value")
    return _save(fig, name)


def spread_and_signals(spread, zscore, position, pair, name=None):
    name = name or f"spread_signals_{pair}.png"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    ax1.plot(spread.index, spread.values, color="steelblue", lw=0.9)
    ax1.set_title(f"{pair}  spread")
    ax1.axhline(spread.mean(), color="grey", ls="--", lw=0.8)

    ax2.plot(zscore.index, zscore.values, color="black", lw=0.8, label="z-score")
    for lvl, c in [(config.ENTRY_Z, "red"), (-config.ENTRY_Z, "green"),
                   (config.EXIT_Z, "orange"), (-config.EXIT_Z, "orange"),
                   (config.STOP_Z, "darkred"), (-config.STOP_Z, "darkred")]:
        ax2.axhline(lvl, color=c, ls=":", lw=0.7)

    longs = position[(position == 1) & (position.shift(1) != 1)]
    shorts = position[(position == -1) & (position.shift(1) != -1)]
    exits = position[(position == 0) & (position.shift(1) != 0)]
    ax2.scatter(longs.index, zscore.reindex(longs.index), marker="^",
                color="green", s=45, label="long entry", zorder=5)
    ax2.scatter(shorts.index, zscore.reindex(shorts.index), marker="v",
                color="red", s=45, label="short entry", zorder=5)
    ax2.scatter(exits.index, zscore.reindex(exits.index), marker="o",
                color="black", s=20, label="exit", zorder=5)
    ax2.set_title(f"{pair}  z-score with entry / exit signals")
    ax2.legend(loc="upper right", fontsize=8)
    return _save(fig, name)


def half_life_chart(hl_dict: dict, name="half_life.png"):
    fig, ax = plt.subplots(figsize=(11, 5))
    labels = list(hl_dict.keys())
    vals = [min(v, 250) for v in hl_dict.values()]  # clip infinities for display
    ax.bar(range(len(labels)), vals, color="teal")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("half-life (trading days)")
    ax.set_title("Ornstein-Uhlenbeck half-life of mean reversion by pair")
    return _save(fig, name)


def hedge_ratio_comparison(static_beta: float, kalman_beta, pair,
                           name=None):
    name = name or f"hedge_ratio_{pair}.png"
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(kalman_beta.index, kalman_beta.values, color="purple", lw=1.0,
            label="Kalman dynamic beta")
    ax.axhline(static_beta, color="black", ls="--", lw=1.2,
               label=f"static OLS beta = {static_beta:.3f}")
    ax.set_title(f"{pair}  static vs Kalman hedge ratio")
    ax.legend()
    return _save(fig, name)


def equity_curves(curves: dict, pair, name=None):
    name = name or f"equity_{pair}.png"
    fig, ax = plt.subplots(figsize=(13, 6))
    for label, eq in curves.items():
        ax.plot(eq.index, eq.values, lw=1.2, label=label)
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_title(f"{pair}  equity curves")
    ax.set_ylabel("growth of $1")
    ax.legend()
    return _save(fig, name)


def bollinger_chart(bands: pd.DataFrame, position: pd.Series, ticker,
                    name=None):
    name = name or f"bollinger_{ticker}.png"
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(bands.index, bands["price"], color="black", lw=0.8, label="price")
    ax.plot(bands.index, bands["mid"], color="blue", lw=0.7, label="middle")
    ax.plot(bands.index, bands["upper"], color="red", lw=0.6, ls="--",
            label="upper")
    ax.plot(bands.index, bands["lower"], color="green", lw=0.6, ls="--",
            label="lower")
    ax.fill_between(bands.index, bands["lower"], bands["upper"], color="grey",
                    alpha=0.08)
    ax.set_title(f"{ticker}  Bollinger Bands mean reversion")
    ax.legend(fontsize=8)
    return _save(fig, name)
