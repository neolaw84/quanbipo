"""Base provider interface for market data."""

from abc import ABC, abstractmethod
from typing import Optional
import pandas as pd


class BaseProvider(ABC):
    """Abstract base class for market data providers."""

    @abstractmethod
    def fetch(
        self,
        ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV data for a ticker.

        Args:
            ticker: The ticker symbol (e.g. ``"AAPL"`` or ``"nyse:qqq"``).
            start: Start date in ``YYYY-MM-DD`` format. ``None`` fetches from
                the earliest available date.
            end: End date in ``YYYY-MM-DD`` format. ``None`` fetches up to
                the most recent available date.

        Returns:
            A :class:`pandas.DataFrame` with columns ``Open``, ``High``,
            ``Low``, ``Close``, ``Volume`` and a :class:`pandas.DatetimeIndex`.
        """
