"""Price download + on-disk caching.

We pull adjusted daily closes from yfinance and cache them to a single CSV.
Yahoo aggressively rate-limits, so downloads run in batches with retries and
every successful pull is persisted. Reruns read the cache and only fetch what
is missing or stale.
"""
from __future__ import annotations

import os
import time

import pandas as pd
import yfinance as yf

import config


def _download_batch(tickers: list[str], period: str | None = None,
                    interval: str = "1d", start=None, end=None,
                    retries: int = 3) -> pd.DataFrame:
    """Download a batch of tickers' close, with simple backoff.

    Either ``period`` (e.g. '5y', '730d') or an explicit ``start``/``end`` date
    range may be given; ``interval`` supports daily ('1d') and intraday
    ('1h', '30m', ...). yfinance auto-adjusts daily bars only.
    """
    kw = dict(interval=interval, auto_adjust=True, progress=False,
              threads=True, group_by="column")
    if start is not None or end is not None:
        kw.update(start=start, end=end)
    else:
        kw.update(period=period)
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(tickers, **kw)
            if raw is None or len(raw) == 0:
                raise RuntimeError("empty frame")
            # With multiple tickers yfinance returns a column MultiIndex.
            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"].copy()
            else:  # single ticker
                close = raw[["Close"]].copy()
                close.columns = tickers
            return close
        except Exception as exc:
            wait = 2 ** attempt
            print(f"[data] batch attempt {attempt}/{retries} failed ({exc}); "
                  f"retry in {wait}s")
            time.sleep(wait)
    print(f"[data] giving up on batch of {len(tickers)} tickers")
    return pd.DataFrame()


def download_panel(tickers: list[str], cache: str, period: str | None = None,
                   interval: str = "1d", start=None, end=None,
                   batch_size: int = 50, force: bool = False) -> pd.DataFrame:
    """General (bars x tickers) close-price downloader with its own cache file.

    Supports daily or intraday bars and either a ``period`` or an explicit
    ``start``/``end`` window. Reruns read ``cache`` unless ``force``.
    """
    if os.path.exists(cache) and not force:
        print(f"[data] loading cached panel from {cache}")
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    frames = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"[data] downloading {i + 1}-{i + len(batch)} of {len(tickers)} "
              f"({interval})")
        close = _download_batch(batch, period=period, interval=interval,
                                start=start, end=end)
        if not close.empty:
            frames.append(close)
        time.sleep(1)  # be polite to Yahoo between batches

    if not frames:
        raise RuntimeError("No data downloaded; check network / rate limits.")

    panel = pd.concat(frames, axis=1)
    panel = panel.loc[:, ~panel.columns.duplicated()].sort_index()
    panel.to_csv(cache)
    print(f"[data] cached {panel.shape[1]} tickers x {panel.shape[0]} bars "
          f"-> {cache}")
    return panel


def download_prices(tickers: list[str], years: int = config.YEARS,
                    batch_size: int = 50, force: bool = False) -> pd.DataFrame:
    """Daily 5y panel into the default cache (back-compat wrapper)."""
    if os.path.exists(config.PRICE_CACHE) and not force:
        print(f"[data] loading cached prices from {config.PRICE_CACHE}")
        return pd.read_csv(config.PRICE_CACHE, index_col=0, parse_dates=True)
    prices = download_panel(tickers, config.PRICE_CACHE, period=f"{years}y",
                            interval="1d", batch_size=batch_size, force=force)
    return prices


def get_benchmark(ticker: str = "SPY", years: int = config.YEARS,
                  force: bool = False) -> pd.Series:
    """Return cached adjusted-close for a benchmark (default SPY)."""
    path = os.path.join(config.DATA_DIR, f"benchmark_{ticker}.csv")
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
    print(f"[data] cached benchmark {ticker} -> {path}")
    return s


def clean_prices(prices: pd.DataFrame, min_obs: int = config.MIN_OBS,
                 coverage: float = 0.9) -> pd.DataFrame:
    """Drop thin/illiquid columns and forward-fill small gaps.

    Crucially we do **not** truncate the whole panel to the latest IPO date.
    With 500 names, a single recent spinoff (e.g. GEV/SOLV/KVUE) would otherwise
    chop the shared window down to a year or two. Instead we keep only tickers
    that span (at least ``coverage`` of) the longest available history, then take
    the common fully-populated window across that long-history subset.
    """
    prices = prices.dropna(axis=1, how="all")
    obs = prices.notna().sum()
    # require both an absolute minimum and near-full coverage of the panel span
    keep = (obs >= min_obs) & (obs >= coverage * obs.max())
    prices = prices.loc[:, keep]
    # forward fill short gaps, then drop rows still fully missing
    prices = prices.ffill(limit=5)
    prices = prices.dropna(how="all")
    # common fully-populated window across the long-history subset
    prices = prices.dropna(axis=0, how="any")
    print(f"[data] cleaned panel: {prices.shape[1]} tickers x {prices.shape[0]} "
          f"days (dropped {keep.size - keep.sum()} short-history names)")
    return prices
