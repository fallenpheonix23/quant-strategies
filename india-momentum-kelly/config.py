"""Configuration for the India (NSE/BSE) momentum + Kelly strategy.

Long-only cross-sectional momentum across a liquid NSE+BSE universe, with
half-Kelly capital allocation. Prices are in INR.
"""
from __future__ import annotations

import os

# --- Paths -----------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "outputs")
PRICE_CACHE = os.path.join(DATA_DIR, "prices.csv")
UNIVERSE_CACHE = os.path.join(DATA_DIR, "universe.csv")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Data ------------------------------------------------------------------
YEARS = 8                       # years of daily history to pull
MIN_OBS = 252                   # drop tickers with fewer trading days than this
BENCHMARK = "^NSEI"             # Nifty 50 index (alt: ^BSESN Sensex)

# --- Momentum signal -------------------------------------------------------
MOM_LOOKBACK = 252              # trailing window for momentum (~12 months)
MOM_SKIP = 21                   # skip most-recent month (12-1 momentum)
VOL_WINDOW = 63                 # window for risk-adjustment / covariance (~3m)
MIN_PRICE = 20.0                # INR; drop penny stocks
RANK_TOP_N = 20                 # number of names to hold (greatest upside)

# --- Kelly allocation ------------------------------------------------------
KELLY_FRACTION = 0.5            # half-Kelly for safety
MAX_GROSS = 1.0                 # cap total invested capital (1.0 = fully invested)
MAX_WEIGHT = 0.15               # cap any single name's weight
COV_LOOKBACK = 126              # window for the covariance estimate (~6m)
SHRINKAGE = 0.2                 # shrink covariance toward diagonal (stability)

# --- Backtest --------------------------------------------------------------
REBALANCE = "ME"                # month-end rebalance (pandas offset alias)
TXN_COST = 0.002                # 0.2% per unit turnover (Indian all-in: STT etc.)
ANNUALISATION = 252

# --- Reproducibility -------------------------------------------------------
SEED = 42
