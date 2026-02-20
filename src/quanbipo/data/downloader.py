"""Stock market data downloader with resume, delta-update, chunking and rate-limit support."""

import os
import logging
import time
from datetime import timedelta
from pathlib import Path
from typing import Callable, List, Optional, Union

import pandas as pd

from quanbipo.data.providers.base import BaseProvider
from quanbipo.data.providers.yahoo import YahooFinanceProvider

logger = logging.getLogger(__name__)

_DEFAULT_DATA_DIR = Path(os.environ.get("QUANBIPO_DATA_DIR", "data"))
_DEFAULT_PROVIDER: BaseProvider = YahooFinanceProvider()

_DEFAULT_CHUNK_DAYS = 14
_DEFAULT_RATE_LIMIT_INITIAL_WAIT = 1.0  # seconds
_DEFAULT_RATE_LIMIT_MAX_RETRIES = 10

RateLimitType = Optional[Union[float, Callable[[int], float]]]


def _ticker_to_filename(ticker: str) -> str:
    """Convert a ticker string to a safe filename stem."""
    return ticker.replace(":", "_").replace("/", "_").upper()


def _load_existing(path: Path) -> pd.DataFrame:
    """Load an existing Parquet file or return an empty DataFrame."""
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def _date_chunks(
    start: pd.Timestamp, end: pd.Timestamp, chunk_days: int
):
    """Yield ``(chunk_start, chunk_end)`` date-string pairs covering *start* to *end*."""
    current = start
    while current < end:
        chunk_end = min(current + timedelta(days=chunk_days), end)
        yield current.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        current = chunk_end


def _fetch_with_retry(
    provider: BaseProvider,
    ticker: str,
    start: Optional[str],
    end: Optional[str],
    rate_limit: RateLimitType,
) -> pd.DataFrame:
    """Fetch a single date-range chunk, retrying on failure with the configured rate limit.

    Args:
        provider: Data provider to use.
        ticker: Ticker symbol to fetch.
        start: Start date string (``YYYY-MM-DD``) or ``None``.
        end: End date string (``YYYY-MM-DD``) or ``None``.
        rate_limit: Controls the retry wait strategy:

            * ``None`` – exponential back-off starting at
              :data:`_DEFAULT_RATE_LIMIT_INITIAL_WAIT` seconds, doubling on
              each failure.
            * ``float`` – constant number of seconds to wait between retries.
            * ``callable(attempt: int) -> float`` – user-supplied function
              that receives the current (1-based) attempt count and returns the
              number of seconds to wait before the next retry.

    Raises:
        Exception: Re-raises the last provider exception when the maximum
            number of retries (:data:`_DEFAULT_RATE_LIMIT_MAX_RETRIES`) is
            exhausted.

    Returns:
        :class:`pandas.DataFrame` returned by the provider.
    """
    wait = _DEFAULT_RATE_LIMIT_INITIAL_WAIT
    for attempt in range(1, _DEFAULT_RATE_LIMIT_MAX_RETRIES + 2):
        try:
            return provider.fetch(ticker, start=start, end=end)
        except Exception as exc:
            if attempt > _DEFAULT_RATE_LIMIT_MAX_RETRIES:
                logger.error(
                    "Max retries (%d) exceeded for %s [%s → %s]: %s",
                    _DEFAULT_RATE_LIMIT_MAX_RETRIES,
                    ticker,
                    start,
                    end,
                    exc,
                )
                raise

            if rate_limit is None:
                sleep_for = wait
                wait *= 2
            elif callable(rate_limit):
                sleep_for = float(rate_limit(attempt))
            else:
                sleep_for = float(rate_limit)

            logger.warning(
                "Fetch failed for %s [%s → %s] (attempt %d/%d), retrying in %.1fs: %s",
                ticker,
                start,
                end,
                attempt,
                _DEFAULT_RATE_LIMIT_MAX_RETRIES,
                sleep_for,
                exc,
            )
            time.sleep(sleep_for)


def download(
    tickers: Union[str, List[str]],
    data_dir: Union[str, Path] = _DEFAULT_DATA_DIR,
    force_restart: bool = False,
    provider: Optional[BaseProvider] = None,
    chunk_size: int = _DEFAULT_CHUNK_DAYS,
    rate_limit: RateLimitType = None,
) -> dict:
    """Download daily OHLCV data for one or more tickers.

    If a partial download already exists the function will resume from the
    last available date unless *force_restart* is ``True``.

    Long date ranges are split into chunks of *chunk_size* calendar days so
    that each individual API request remains small.  When a chunk request
    fails the function waits according to *rate_limit* and retries; after
    :data:`_DEFAULT_RATE_LIMIT_MAX_RETRIES` (10) consecutive failures for the
    same chunk it re-raises the last exception.

    Args:
        tickers: A single ticker string or a list of ticker strings.
            Exchange prefixes are supported, e.g. ``"asx:ivv"``,
            ``"sgx:o39"``, ``"nyse:qqq"``.
        data_dir: Directory where downloaded data is stored as Parquet files.
            Defaults to the ``QUANBIPO_DATA_DIR`` environment variable or
            ``"data"`` in the current working directory.
        force_restart: When ``True`` existing data is discarded and the full
            history is re-downloaded.
        provider: A :class:`~quanbipo.data.providers.base.BaseProvider`
            instance.  Defaults to
            :class:`~quanbipo.data.providers.yahoo.YahooFinanceProvider`.
        chunk_size: Number of calendar days to request per API call.
            Defaults to ``14``.  Only applied when a *start* date is known
            (i.e. on resume); for a fresh full-history download the provider
            is called once without chunking.
        rate_limit: Controls the wait strategy when a chunk request fails:

            * ``None`` (default) – exponential back-off: wait doubles from
              1 s on each consecutive failure; raises after 10 retries.
            * ``float`` – constant wait time (seconds) between retries.
            * ``callable(attempt: int) -> float`` – user-supplied function
              returning the number of seconds to sleep before the next retry.

    Returns:
        A dict mapping each ticker string to its :class:`pandas.DataFrame`.
    """
    if isinstance(tickers, str):
        tickers = [tickers]

    if provider is None:
        provider = _DEFAULT_PROVIDER

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {}
    for ticker in tickers:
        path = data_dir / f"{_ticker_to_filename(ticker)}.parquet"
        existing = pd.DataFrame() if force_restart else _load_existing(path)

        start: Optional[str] = None
        if not existing.empty:
            last_date = existing.index.max()
            # resume from the day after the last recorded date
            start = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            logger.info("Resuming %s from %s", ticker, start)

        try:
            if start is not None:
                # Chunk the date range from *start* to today
                today = pd.Timestamp.today().normalize()
                start_ts = pd.Timestamp(start)
                chunks_data: List[pd.DataFrame] = []
                for chunk_start, chunk_end in _date_chunks(start_ts, today, chunk_size):
                    chunk_df = _fetch_with_retry(
                        provider, ticker, chunk_start, chunk_end, rate_limit
                    )
                    if not chunk_df.empty:
                        chunks_data.append(chunk_df)
                new_data = (
                    pd.concat(chunks_data)
                    .pipe(lambda df: df[~df.index.duplicated(keep="last")])
                    .sort_index()
                    if chunks_data
                    else pd.DataFrame()
                )
            else:
                # Full history: single provider call (no chunking)
                new_data = _fetch_with_retry(provider, ticker, None, None, rate_limit)
        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", ticker, exc)
            results[ticker] = existing
            continue

        if new_data.empty:
            logger.info("No new data for %s", ticker)
            results[ticker] = existing
            continue

        combined = (
            pd.concat([existing, new_data])
            .pipe(lambda df: df[~df.index.duplicated(keep="last")])
            .sort_index()
        )
        combined.to_parquet(path)
        results[ticker] = combined
        logger.info("Saved %d rows for %s", len(combined), ticker)

    return results


def update(
    tickers: Union[str, List[str]],
    data_dir: Union[str, Path] = _DEFAULT_DATA_DIR,
    provider: Optional[BaseProvider] = None,
    chunk_size: int = _DEFAULT_CHUNK_DAYS,
    rate_limit: RateLimitType = None,
) -> dict:
    """Delta-update existing data for one or more tickers.

    Equivalent to calling :func:`download` with ``force_restart=False``.
    Intended for use in cronjobs.

    Args:
        tickers: A single ticker string or a list of ticker strings.
        data_dir: Directory where downloaded data is stored.
        provider: Data provider to use.
        chunk_size: Number of calendar days per API request (default: ``14``).
        rate_limit: Retry wait strategy — see :func:`download` for details.

    Returns:
        A dict mapping each ticker string to its updated :class:`pandas.DataFrame`.
    """
    return download(
        tickers,
        data_dir=data_dir,
        force_restart=False,
        provider=provider,
        chunk_size=chunk_size,
        rate_limit=rate_limit,
    )
