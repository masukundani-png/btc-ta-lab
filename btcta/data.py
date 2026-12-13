"""Loading price data. Bring your own CSV (e.g. a Yahoo Finance BTC-AUD export)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def load_prices(path: str, date_col: str | None = None, price_col: str | None = None) -> pd.Series:
    """Read a CSV into a daily close-price Series indexed by date.

    Auto-detects common column names (Date/Timestamp, Close/Adj Close/Price).
    """
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    dc = date_col or next((cols[k] for k in ("date", "timestamp", "time") if k in cols), df.columns[0])
    pc = price_col or next((cols[k] for k in ("close", "adj close", "price", "weighted_price") if k in cols), None)
    if pc is None:
        raise ValueError(f"Cannot find a price column in {list(df.columns)}; pass price_col")
    s = pd.Series(pd.to_numeric(df[pc], errors="coerce").values,
                  index=pd.to_datetime(df[dc], utc=True).dt.tz_localize(None).dt.normalize(), name="price")
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    if (s <= 0).any():
        raise ValueError("Prices must be positive")
    return s


def log_returns(prices: pd.Series) -> pd.Series:
    """Eqn (1): R_t = log P_t - log P_{t-1}."""
    return np.log(prices).diff().dropna().rename("ret")


def synthetic_prices(n: int = 2000, seed: int = 7, momentum: float = 0.08) -> pd.Series:
    """Synthetic BTC-like series (fat tails, vol clustering, mild momentum) for demos/tests only."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    vol = 0.03
    for t in range(1, n):
        vol = np.sqrt(1e-5 + 0.1 * r[t - 1] ** 2 + 0.88 * vol**2)
        r[t] = 0.0008 + momentum * r[t - 1] + vol * rng.standard_t(5) * np.sqrt(3 / 5)
    idx = pd.date_range("2015-01-01", periods=n, freq="D")
    return pd.Series(1000 * np.exp(np.cumsum(r)), index=idx, name="price")


# ---------------------------------------------------------------- live fetching (Yahoo Finance)
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

PAIRS = ("BTC-USD", "BTC-AUD", "BTC-EUR", "BTC-JPY", "BTC-ZAR")  # the paper's four + USD
DEFAULT_MARKET = "URTH"   # iShares MSCI World ETF: tradable proxy for the paper's MSCI benchmark
RF_SYMBOL = "^IRX"        # 13-week US T-bill yield, quoted in percent
_YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?{qs}"
CACHE_DIR = os.environ.get("BTCTA_CACHE", os.path.expanduser("~/.cache/btcta"))


class FetchError(RuntimeError):
    pass


def parse_yahoo_chart(payload: dict, symbol: str = "", positive: bool = True) -> pd.Series:
    """Turn a Yahoo v8 chart JSON payload into a daily close Series (pure function, no network)."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise FetchError(f"Yahoo error for {symbol}: {chart['error'].get('description', chart['error'])}")
    res = chart.get("result")
    if not res:
        raise FetchError(f"No data returned for {symbol}")
    r = res[0]
    ts, close = r.get("timestamp"), (r.get("indicators", {}).get("quote") or [{}])[0].get("close")
    if not ts or not close:
        raise FetchError(f"Empty price history for {symbol}")
    s = pd.Series(close, index=pd.to_datetime(ts, unit="s").normalize(), dtype="float64", name="price")
    s = s[~s.index.duplicated(keep="last")].dropna()
    if s.empty or (positive and (s <= 0).any()):
        raise FetchError(f"Unusable prices for {symbol}")
    return s.sort_index()


def fetch_prices(symbol: str, start: str = "2015-01-01", end: str | None = None, cache_hours: float = 6.0,
                 timeout: int = 20, opener=urllib.request.urlopen, positive: bool = True) -> pd.Series:
    """Daily closes for `symbol` from Yahoo Finance, cached on disk for `cache_hours`.

    On a network failure a stale cache is used if one exists (with a warning), otherwise FetchError.
    `opener` is injectable for tests.
    """
    if not symbol or any(c in symbol for c in " /\\?&#"):
        raise ValueError(f"Bad symbol: {symbol!r}")
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(pd.Timestamp(end, tz="UTC").timestamp()) if end else int(time.time()) + 86400
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{symbol.replace('^', '_')}_{start}_{end or 'now'}.json")
    fresh = os.path.exists(cache) and (time.time() - os.path.getmtime(cache)) < cache_hours * 3600
    if fresh:
        return parse_yahoo_chart(json.load(open(cache)), symbol, positive)
    url = _YAHOO.format(sym=urllib.parse.quote(symbol), qs=urllib.parse.urlencode(
        {"period1": p1, "period2": p2, "interval": "1d", "events": "history"}))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (btc-ta-lab)"})
    try:
        with opener(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode())
        series = parse_yahoo_chart(payload, symbol, positive)   # validate before caching
        json.dump(payload, open(cache, "w"))
        return series
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        if os.path.exists(cache):
            import warnings
            warnings.warn(f"Live fetch failed for {symbol} ({e}); using stale cache")
            return parse_yahoo_chart(json.load(open(cache)), symbol, positive)
        raise FetchError(f"Could not fetch {symbol} from Yahoo Finance: {e}") from e


# Pairs Yahoo doesn't list directly are derived as BTC-USD x (USD -> quote currency FX rate).
DERIVED = {"BTC-ZAR": "ZAR=X"}


def fetch_pair(symbol: str, start: str = "2015-01-01", end: str | None = None, **kw) -> pd.Series:
    """BTC price in a quote currency. Direct from Yahoo where listed, else BTC-USD x FX (e.g. BTC-ZAR).

    The FX series only has weekday quotes, so it is forward-filled onto crypto's 7-day calendar.
    """
    if symbol not in DERIVED:
        return fetch_prices(symbol, start, end=end, **kw)
    usd = fetch_prices("BTC-USD", start, end=end, **kw)
    fx = fetch_prices(DERIVED[symbol], start, end=end, **kw)
    fx = fx.reindex(usd.index.union(fx.index)).ffill().reindex(usd.index)
    out = (usd * fx).dropna().rename("price")
    if out.empty:
        raise FetchError(f"No overlapping BTC-USD and {DERIVED[symbol]} data for {symbol}")
    return out


def fetch_rf(start: str = "2015-01-01", end: str | None = None, **kw) -> float:
    """Average annual risk-free rate over the period, as a decimal (0.04 = 4%), from the 13-week T-bill yield."""
    return float(fetch_prices(RF_SYMBOL, start, end, positive=False, **kw).mean() / 100.0)
