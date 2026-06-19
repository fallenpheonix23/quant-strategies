"""Plots for the India momentum + Kelly strategy."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config


def _save(fig, name):
    path = os.path.join(config.OUTPUT_DIR, name)
    fig.tight_layout(); fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig); print(f"[plot] wrote {path}"); return path


def equity_vs_benchmark(equity, benchmark, name="equity_vs_nifty.png"):
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(equity.index, equity.values, lw=1.5, label="momentum + Kelly")
    b = benchmark.reindex(equity.index).ffill()
    b = b / b.iloc[0]
    ax.plot(b.index, b.values, lw=1.3, ls="--", color="grey",
            label=config.BENCHMARK)
    ax.axhline(1.0, color="black", lw=0.6)
    ax.set_title("Strategy equity vs benchmark (growth of ₹1)")
    ax.set_ylabel("growth of ₹1"); ax.legend()
    return _save(fig, name)


def drawdown(equity, name="drawdown.png"):
    dd = equity / equity.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.fill_between(dd.index, dd.values, 0, color="firebrick", alpha=0.4)
    ax.set_title("Strategy drawdown"); ax.set_ylabel("drawdown")
    return _save(fig, name)


def exposure(holdings, name="exposure.png"):
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(holdings.index, holdings["gross"], lw=1.2, color="teal")
    ax.set_title("Gross invested exposure (Kelly)"); ax.set_ylabel("gross")
    ax.set_ylim(0, max(1.05, holdings["gross"].max() * 1.1))
    return _save(fig, name)
