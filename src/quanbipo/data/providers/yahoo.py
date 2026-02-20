"""Yahoo Finance data provider."""

from typing import Optional
import pandas as pd

from quanbipo.data.providers.base import BaseProvider


def _normalize_ticker(ticker: str) -> str:
    """Convert exchange-prefixed tickers to Yahoo Finance format.

    Examples:
        - ``"nyse:qqq"`` → ``"QQQ"``
        - ``"asx:ivv"`` → ``"IVV.AX"``
        - ``"sgx:o39"`` → ``"O39.SI"``
        - ``"AAPL"`` → ``"AAPL"``
    """
    _EXCHANGE_SUFFIX = {
        "asx": ".AX",
        "sgx": ".SI",
        "hkex": ".HK",
        "lse": ".L",
        "tsx": ".TO",
        "nse": ".NS",
        "bse": ".BO",
    }
    if ":" in ticker:
        exchange, symbol = ticker.split(":", 1)
        exchange = exchange.lower()
        symbol = symbol.upper()
        suffix = _EXCHANGE_SUFFIX.get(exchange, "")
        return f"{symbol}{suffix}"
    return ticker.upper()


class YahooFinanceProvider(BaseProvider):
    """Market data provider backed by Yahoo Finance via *yfinance*."""

    def fetch(
        self,
        ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV data from Yahoo Finance.

        Args:
            ticker: Ticker symbol. Exchange prefixes such as ``"asx:ivv"`` are
                automatically converted to the Yahoo Finance format.
            start: Start date in ``YYYY-MM-DD`` format.
            end: End date in ``YYYY-MM-DD`` format.

        Returns:
            :class:`pandas.DataFrame` with a :class:`~pandas.DatetimeIndex`
            and columns ``Open``, ``High``, ``Low``, ``Close``, ``Volume``.
        """
        import yfinance as yf

        yf_ticker = _normalize_ticker(ticker)
        kwargs: dict = {"auto_adjust": True}
        if start:
            kwargs["start"] = start
        if end:
            kwargs["end"] = end

        raw = yf.download(yf_ticker, progress=False, **kwargs)

        if raw.empty:
            return raw

        # Flatten MultiIndex columns produced by yfinance >=0.2.38
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in raw.columns]
        return raw[keep]
