"""Stock market data downloader with resume and delta-update support."""

import os
import logging
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from quanbipo.data.providers.base import BaseProvider
from quanbipo.data.providers.yahoo import YahooFinanceProvider

logger = logging.getLogger(__name__)

_DEFAULT_DATA_DIR = Path(os.environ.get("QUANBIPO_DATA_DIR", "data"))
_DEFAULT_PROVIDER: BaseProvider = YahooFinanceProvider()


def _ticker_to_filename(ticker: str) -> str:
    """Convert a ticker string to a safe filename stem."""
    return ticker.replace(":", "_").replace("/", "_").upper()


def _load_existing(path: Path) -> pd.DataFrame:
    """Load an existing Parquet file or return an empty DataFrame."""
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


def download(
    tickers: Union[str, List[str]],
    data_dir: Union[str, Path] = _DEFAULT_DATA_DIR,
    force_restart: bool = False,
    provider: Optional[BaseProvider] = None,
) -> dict:
    """Download daily OHLCV data for one or more tickers.

    If a partial download already exists the function will resume from the
    last available date unless *force_restart* is ``True``.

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
            instance.  Defaults to :class:`~quanbipo.data.providers.yahoo.YahooFinanceProvider`.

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
            new_data = provider.fetch(ticker, start=start)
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
) -> dict:
    """Delta-update existing data for one or more tickers.

    Equivalent to calling :func:`download` with ``force_restart=False``.
    Intended for use in cronjobs.

    Args:
        tickers: A single ticker string or a list of ticker strings.
        data_dir: Directory where downloaded data is stored.
        provider: Data provider to use.

    Returns:
        A dict mapping each ticker string to its updated :class:`pandas.DataFrame`.
    """
    return download(tickers, data_dir=data_dir, force_restart=False, provider=provider)
