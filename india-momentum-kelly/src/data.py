"""Price download + caching for Indian equities (yfinance, INR).

Same batch-download-with-retries pattern as elsewhere; Yahoo rate-limits hard,
so everything is cached. NSE tickers end in ``.NS`` and BSE in ``.BO``.
"""
from __future__ import annotations

import os
import time

import pandas as pd
import yfinance as yf

import config


def _download_batch(tickers, period, retries=3) -> pd.DataFrame:
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(tickers, period=period, interval="1d",
                              auto_adjust=True, progress=False, threads=True,
                              group_by="column")
            if raw is None or len(raw) == 0:
                raise RuntimeError("empty frame")
            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"].copy()
            else:
                close = raw[["Close"]].copy()
                close.columns = tickers
            return close
        except Exception as exc:
            wait = 2 ** attempt
            print(f"[data] attempt {attempt}/{retries} failed ({exc}); "
                  f"retry {wait}s")
            time.sleep(wait)
    return pd.DataFrame()


def download_prices(tickers, years=config.YEARS, batch_size=50,
                    force=False) -> pd.DataFrame:
    """(dates x tickers) adjusted closes in INR, cached to disk."""
    if os.path.exists(config.PRICE_CACHE) and not force:
        print(f"[data] loading cached prices from {config.PRICE_CACHE}")
        return pd.read_csv(config.PRICE_CACHE, index_col=0, parse_dates=True)

    period = f"{years}y"
    frames = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"[data] downloading {i + 1}-{i + len(batch)} of {len(tickers)}")
        close = _download_batch(batch, period)
        if not close.empty:
            frames.append(close)
        time.sleep(1)
    if not frames:
        raise RuntimeError("No price data downloaded; check network/limits.")

    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()].sort_index()
    prices.to_csv(config.PRICE_CACHE)
    print(f"[data] cached {prices.shape[1]} tickers x {prices.shape[0]} days "
          f"-> {config.PRICE_CACHE}")
    return prices


def get_benchmark(ticker=config.BENCHMARK, years=config.YEARS,
                  force=False) -> pd.Series:
    """Cached benchmark index close (default Nifty 50)."""
    path = os.path.join(config.DATA_DIR, f"benchmark_{ticker.strip('^')}.csv")
    if os.path.exists(path) and not force:
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        s.name = ticker
        return s
    close = _download_batch([ticker], f"{years}y")
    if close.empty:
        raise RuntimeError(f"Could not download benchmark {ticker}")
    s = close.iloc[:, 0].dropna()
    s.name = ticker
    s.to_frame().to_csv(path)
    return s


def clean_prices(prices, min_obs=config.MIN_OBS, min_price=config.MIN_PRICE,
                 coverage=0.8) -> pd.DataFrame:
    """Drop illiquid / short-history / penny names; forward-fill small gaps.

    Like the equities cleaner elsewhere, we keep long-history names rather than
    truncating the whole panel to the newest listing.
    """
    prices = prices.dropna(axis=1, how="all")
    obs = prices.notna().sum()
    keep = (obs >= min_obs) & (obs >= coverage * obs.max())
    prices = prices.loc[:, keep]
    prices = prices.ffill(limit=5)
    # drop persistent penny stocks (median price below floor)
    keep_px = prices.median() >= min_price
    prices = prices.loc[:, keep_px]
    prices = prices.dropna(how="all").dropna(axis=0, how="any")
    print(f"[data] cleaned panel: {prices.shape[1]} tickers x {prices.shape[0]} "
          f"days")
    return prices
