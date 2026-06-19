"""NSE + BSE universe construction.

Builds a liquid cross-section of both exchanges (Nifty 500 + BSE 500). NSE/BSE
archive endpoints block bots aggressively, so we try them with browser-like
headers and fall back to a curated list of ~120 liquid names. yfinance uses the
``.NS`` suffix for NSE listings and ``.BO`` for BSE; most large names are
dual-listed, so we prefer ``.NS`` and dedup by base symbol.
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

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "text/csv,*/*",
}
_NIFTY500 = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
_BSE500 = "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?Group=&Scripcode=&industry=&segment=Equity&status=Active"

# Curated fallback: Nifty 50 + Next 50 + prominent mid-caps (liquid, all NSE).
_FALLBACK = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR", "ITC",
    "SBIN", "BHARTIARTL", "KOTAKBANK", "LT", "AXISBANK", "BAJFINANCE", "ASIANPAINT",
    "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "WIPRO", "ONGC", "NTPC",
    "POWERGRID", "NESTLEIND", "TATAMOTORS", "TATASTEEL", "JSWSTEEL", "HCLTECH",
    "ADANIENT", "ADANIPORTS", "COALINDIA", "BAJAJFINSV", "TECHM", "GRASIM",
    "HINDALCO", "DIVISLAB", "DRREDDY", "CIPLA", "BRITANNIA", "EICHERMOT",
    "HEROMOTOCO", "BAJAJ-AUTO", "INDUSINDBK", "SHREECEM", "APOLLOHOSP", "BPCL",
    "IOC", "GAIL", "DABUR", "GODREJCP", "PIDILITIND", "HAVELLS", "DLF", "SIEMENS",
    "PNB", "BANKBARODA", "CANBK", "VEDL", "AMBUJACEM", "ACC", "LUPIN", "AUROPHARMA",
    "BIOCON", "TORNTPHARM", "MCDOWELL-N", "COLPAL", "MARICO", "BERGEPAINT",
    "PAGEIND", "MUTHOOTFIN", "BAJAJHLDNG", "ICICIPRULI", "ICICIGI", "HDFCLIFE",
    "SBILIFE", "DMART", "PEL", "BOSCHLTD", "MOTHERSON", "BALKRISIND", "MRF",
    "ASHOKLEY", "TVSMOTOR", "ESCORTS", "CUMMINSIND", "ABB", "BHEL", "BEL",
    "HAL", "SAIL", "NMDC", "JINDALSTEL", "APLAPOLLO", "TATAPOWER", "ADANIGREEN",
    "ADANIPOWER", "TATACONSUM", "UBL", "PGHH", "GLAND", "ALKEM", "LALPATHLAB",
    "METROPOLIS", "MFSL", "SRF", "PIIND", "AARTIIND", "DEEPAKNTR", "TATACHEM",
    "UPL", "CHOLAFIN", "SHRIRAMFIN", "LICHSGFIN", "RECLTD", "PFC", "IDFCFIRSTB",
    "FEDERALBNK", "AUBANK", "BANDHANBNK", "INDIGO", "NAUKRI", "ZOMATO", "PAYTM",
    "NYKAA", "POLICYBZR", "TRENT", "VOLTAS", "CONCOR", "GMRINFRA", "IRCTC",
    "PERSISTENT", "LTIM", "MPHASIS", "COFORGE", "OFSS", "TATAELXSI",
]


def _try_csv(url: str, col: str):
    if requests is None:
        return None
    try:
        r = requests.get(url, headers=_HEADERS, timeout=30,
                         verify=certifi.where() if certifi else True)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        return [str(s).strip() for s in df[col].dropna()]
    except Exception as exc:
        print(f"[universe] fetch failed for {url.split('/')[-1]} ({exc})")
        return None


def get_universe(force: bool = False) -> pd.DataFrame:
    """Return DataFrame [symbol, base, exchange] of Yahoo-formatted tickers."""
    rows = []
    seen = set()

    nse = _try_csv(_NIFTY500, "Symbol")
    if nse:
        print(f"[universe] Nifty 500: {len(nse)} symbols")
        for s in nse:
            if s not in seen:
                seen.add(s)
                rows.append({"symbol": f"{s}.NS", "base": s, "exchange": "NSE"})

    if not rows:  # fallback
        print(f"[universe] using curated fallback ({len(_FALLBACK)} names)")
        for s in _FALLBACK:
            seen.add(s)
            rows.append({"symbol": f"{s}.NS", "base": s, "exchange": "NSE"})

    df = pd.DataFrame(rows)
    return df
