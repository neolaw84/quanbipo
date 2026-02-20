"""Tests for the data downloader module."""

import os
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pandas as pd
import pytest

from quanbipo.data.downloader import (
    _ticker_to_filename,
    _load_existing,
    download,
    update,
)
from quanbipo.data.providers.yahoo import YahooFinanceProvider, _normalize_ticker


# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------

def _make_ohlcv(dates, base=100.0):
    """Create a minimal OHLCV DataFrame for testing."""
    n = len(dates)
    return pd.DataFrame(
        {
            "Open": [base] * n,
            "High": [base + 1] * n,
            "Low": [base - 1] * n,
            "Close": [base + 0.5] * n,
            "Volume": [1_000_000] * n,
        },
        index=pd.to_datetime(dates),
    )


# ---------------------------------------------------------------------------
# Unit tests: helpers
# ---------------------------------------------------------------------------

def test_ticker_to_filename_simple():
    assert _ticker_to_filename("AAPL") == "AAPL"


def test_ticker_to_filename_with_exchange():
    assert _ticker_to_filename("asx:ivv") == "ASX_IVV"


def test_ticker_to_filename_slash():
    assert _ticker_to_filename("BRK/B") == "BRK_B"


def test_load_existing_missing(tmp_path):
    df = _load_existing(tmp_path / "nonexistent.parquet")
    assert df.empty


def test_load_existing_returns_data(tmp_path):
    path = tmp_path / "test.parquet"
    df = _make_ohlcv(["2024-01-01", "2024-01-02"])
    df.to_parquet(path)
    loaded = _load_existing(path)
    assert len(loaded) == 2


# ---------------------------------------------------------------------------
# Unit tests: Yahoo Finance ticker normalisation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("nyse:qqq", "QQQ"),
    ("asx:ivv", "IVV.AX"),
    ("sgx:o39", "O39.SI"),
    ("AAPL", "AAPL"),
    ("hkex:0700", "0700.HK"),
])
def test_normalize_ticker(raw, expected):
    assert _normalize_ticker(raw) == expected


# ---------------------------------------------------------------------------
# Unit tests: download function
# ---------------------------------------------------------------------------

def test_download_single_ticker(tmp_path):
    mock_provider = MagicMock()
    mock_provider.fetch.return_value = _make_ohlcv(["2024-01-01", "2024-01-02"])

    result = download("AAPL", data_dir=tmp_path, provider=mock_provider)

    assert "AAPL" in result
    assert len(result["AAPL"]) == 2
    parquet_path = tmp_path / "AAPL.parquet"
    assert parquet_path.exists()


def test_download_multiple_tickers(tmp_path):
    mock_provider = MagicMock()
    mock_provider.fetch.side_effect = [
        _make_ohlcv(["2024-01-01"]),
        _make_ohlcv(["2024-01-01"]),
    ]

    result = download(["AAPL", "MSFT"], data_dir=tmp_path, provider=mock_provider)

    assert "AAPL" in result
    assert "MSFT" in result


def test_download_resumes_from_last_date(tmp_path):
    existing_df = _make_ohlcv(["2024-01-01", "2024-01-02"])
    path = tmp_path / "AAPL.parquet"
    existing_df.to_parquet(path)

    mock_provider = MagicMock()
    new_data = _make_ohlcv(["2024-01-03"])
    mock_provider.fetch.return_value = new_data

    result = download("AAPL", data_dir=tmp_path, provider=mock_provider)

    # Provider should be called with start = day after last existing date in the first chunk
    first_call_kwargs = mock_provider.fetch.call_args_list[0][1]
    assert first_call_kwargs.get("start") == "2024-01-03"
    assert len(result["AAPL"]) == 3


def test_download_force_restart(tmp_path):
    existing_df = _make_ohlcv(["2024-01-01", "2024-01-02"])
    path = tmp_path / "AAPL.parquet"
    existing_df.to_parquet(path)

    mock_provider = MagicMock()
    mock_provider.fetch.return_value = _make_ohlcv(["2024-01-01"])

    download("AAPL", data_dir=tmp_path, force_restart=True, provider=mock_provider)

    # start should not be set when force_restart=True
    call_kwargs = mock_provider.fetch.call_args[1]
    assert call_kwargs.get("start") is None


def test_download_handles_empty_new_data(tmp_path):
    mock_provider = MagicMock()
    mock_provider.fetch.return_value = pd.DataFrame()

    result = download("AAPL", data_dir=tmp_path, provider=mock_provider)
    assert result["AAPL"].empty


def test_download_handles_provider_exception(tmp_path):
    mock_provider = MagicMock()
    mock_provider.fetch.side_effect = Exception("network error")

    with patch("quanbipo.data.downloader.time.sleep"):
        result = download("AAPL", data_dir=tmp_path, provider=mock_provider)
    assert "AAPL" in result  # graceful degradation


def test_download_deduplicates_rows(tmp_path):
    existing_df = _make_ohlcv(["2024-01-01", "2024-01-02"])
    path = tmp_path / "AAPL.parquet"
    existing_df.to_parquet(path)

    mock_provider = MagicMock()
    # Overlapping data
    mock_provider.fetch.return_value = _make_ohlcv(["2024-01-02", "2024-01-03"])

    result = download("AAPL", data_dir=tmp_path, provider=mock_provider)
    # Should have 3 unique dates
    assert len(result["AAPL"]) == 3


# ---------------------------------------------------------------------------
# Unit tests: update function
# ---------------------------------------------------------------------------

def test_update_calls_download_without_force_restart(tmp_path):
    mock_provider = MagicMock()
    mock_provider.fetch.return_value = _make_ohlcv(["2024-01-01"])

    result = update("AAPL", data_dir=tmp_path, provider=mock_provider)
    assert "AAPL" in result
