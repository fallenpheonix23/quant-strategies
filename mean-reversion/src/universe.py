"""S&P 500 universe.

Pulls the current constituent list from Wikipedia. If that fails (no network,
layout change), falls back to a small hard-coded list so the rest of the
pipeline still runs end-to-end.
"""
from __future__ import annotations

import io

import pandas as pd

try:
    import requests
    import certifi
except Exception:  # pragma: no cover
    requests = None
    certifi = None

_FALLBACK = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "GOOG", "META", "BRK-B", "JPM",
    "JNJ", "V", "PG", "XOM", "HD", "MA", "CVX", "ABBV", "PFE", "KO", "PEP",
    "BAC", "WMT", "MRK", "TMO", "COST", "DIS", "CSCO", "ACN", "MCD", "ABT",
]

_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def get_sp500_table() -> pd.DataFrame:
    """Return the S&P 500 constituent table with Yahoo-formatted Symbol and
    GICS Sector / Sub-Industry columns. Empty frame on failure."""
    try:
        # macOS python.org builds often lack a CA bundle for urllib, so fetch
        # the page with requests + certifi and parse the HTML from memory.
        if requests is not None:
            headers = {"User-Agent": "Mozilla/5.0 (mean-reversion research)"}
            resp = requests.get(_WIKI_URL, headers=headers, timeout=30,
                                verify=certifi.where() if certifi else True)
            resp.raise_for_status()
            tables = pd.read_html(io.StringIO(resp.text))
        else:
            tables = pd.read_html(_WIKI_URL)
        df = tables[0].copy()
        df["Symbol"] = (df["Symbol"].astype(str)
                        .str.replace(".", "-", regex=False).str.strip())
        df = df[df["Symbol"].str.upper() != "NAN"]
        return df
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[universe] Wikipedia fetch failed ({exc}); using fallback list.")
        return pd.DataFrame()


def get_sp500_tickers() -> list[str]:
    """Return current S&P 500 tickers (Yahoo-formatted, e.g. BRK-B)."""
    df = get_sp500_table()
    if not df.empty and len(df) >= 400:
        return sorted(set(df["Symbol"].tolist()))
    return sorted(set(_FALLBACK))


def get_sectors() -> dict[str, str]:
    """Map ticker -> GICS sector. Empty dict if the table can't be fetched."""
    df = get_sp500_table()
    if df.empty:
        return {}
    col = "GICS Sector" if "GICS Sector" in df.columns else df.columns[2]
    return dict(zip(df["Symbol"], df[col].astype(str)))
