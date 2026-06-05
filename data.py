"""
Alpaca data layer: cached, rate-limit-tolerant bar fetching.

Why this exists:
  The original backtest hit Alpaca's rate limiter on big / bear-period runs,
  which silently corrupted results (a documented caveat in the strategy file).
  Every request now goes through:
    - exponential-backoff retries  -> survives 429s and transient errors
    - an on-disk cache (cache/)     -> identical requests cost ZERO API calls,
                                       so re-running a backtest is instant and
                                       never re-triggers the rate limiter.
"""

import time
import pickle
import hashlib
from pathlib import Path

from alpaca_trade_api.rest import REST

CACHE_DIR = Path(__file__).parent / "cache"


class DataClient:
    def __init__(self, key, secret,
                 base_url="https://paper-api.alpaca.markets",
                 feed="iex", use_cache=True, max_retries=5, backoff_base=1.0):
        self.api = REST(key, secret, base_url=base_url)
        self.feed = feed
        self.use_cache = use_cache
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        if use_cache:
            CACHE_DIR.mkdir(exist_ok=True)

    def _cache_path(self, symbol, timeframe, start, end, feed):
        key = f"{symbol}|{timeframe}|{start}|{end}|{feed}"
        h = hashlib.md5(key.encode()).hexdigest()[:10]
        return CACHE_DIR / f"{symbol}_{timeframe}_{start}_{end}_{feed}_{h}.pkl"

    def get_bars(self, symbol, timeframe, start, end, feed=None):
        """Return a bars DataFrame, served from cache when possible."""
        feed = feed or self.feed
        path = self._cache_path(symbol, timeframe, start, end, feed) if self.use_cache else None

        if path is not None and path.exists():
            try:
                return pickle.loads(path.read_bytes())
            except Exception:
                pass  # corrupt cache entry -> just refetch

        df = self._fetch_with_retry(symbol, timeframe, start, end, feed)

        if path is not None and df is not None and not df.empty:
            try:
                path.write_bytes(pickle.dumps(df))
            except Exception:
                pass  # caching is best-effort; never fail a run over it
        return df

    def _fetch_with_retry(self, symbol, timeframe, start, end, feed):
        last_err = None
        for attempt in range(self.max_retries):
            try:
                bars = self.api.get_bars(symbol, timeframe, start=start, end=end, feed=feed)
                return bars.df
            except Exception as e:
                last_err = e
                # exponential backoff: 1s, 2s, 4s, 8s, ...
                time.sleep(self.backoff_base * (2 ** attempt))
        raise RuntimeError(
            f"Failed to fetch {symbol} {timeframe} after {self.max_retries} "
            f"retries: {last_err}"
        )
