"""Central configuration for the mean-reversion project.

All tunables live here so the pipeline and individual modules share one source
of truth. Paths are absolute so scripts run correctly from any working dir.
"""
from __future__ import annotations

import os

# --- Paths -----------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "outputs")
PRICE_CACHE = os.path.join(DATA_DIR, "prices.csv")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Data ------------------------------------------------------------------
YEARS = 5                      # years of daily history to pull
MIN_OBS = 252                  # drop tickers with fewer trading days than this

# --- Cointegration screen --------------------------------------------------
COINT_PVALUE = 0.05            # Engle-Granger p-value cutoff to keep a pair
TOP_N_PAIRS = 10               # how many best pairs to carry into modelling
HEATMAP_TOP = 20               # pairs shown on the cointegration heatmap

# --- Signal thresholds (z-score of the spread) ----------------------------
# Best-return configuration (in-sample half-life-filtered portfolio:
# +38.95% total / +7.00% CAGR / Sharpe 1.77 over 5y). NB: this is the
# full-sample-selection result; see README for the out-of-sample caveat.
ENTRY_Z = 2.0                  # open a position when |z| crosses this
EXIT_Z = 0.5                   # close when |z| falls back inside this
STOP_Z = 3.5                   # bail out when |z| blows past this

# --- Pair quality filter (from the win/loss study) -------------------------
# Trading only fast-mean-reverting pairs is the single biggest improvement:
# it lifts trade win rate ~66%->69% and roughly doubles portfolio Sharpe.
# Keep only pairs whose OU half-life is finite and <= this many days.
HL_MAX = 18.0

# --- Single-asset / Bollinger ----------------------------------------------
ZSCORE_WINDOW = 20             # rolling window for z-score & bands
BOLLINGER_K = 2.0              # band width in standard deviations

# --- Backtest --------------------------------------------------------------
TXN_COST = 0.001               # 0.1% cost per unit turnover (per leg)
ANNUALISATION = 252            # trading days per year for Sharpe etc.

# --- Regime filter ---------------------------------------------------------
VOL_WINDOW = 60                # rolling window for realised vol (days)
VOL_PCTILE = 0.80              # disable trading when vol above this percentile

# --- Walk-forward optimisation ---------------------------------------------
WF_TRAIN = 504                 # ~2y in-sample window (trading days)
WF_TEST = 126                  # ~6m out-of-sample step
WF_Z_GRID = [1.5, 2.0, 2.5, 3.0]   # entry-z candidates to optimise over

# --- Reproducibility -------------------------------------------------------
SEED = 42
