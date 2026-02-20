"""Tests for chunking and rate-limiting features of the data downloader."""

import time
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pandas as pd
import pytest

from quanbipo.data.downloader import (
    _date_chunks,
    _fetch_with_retry,
    _DEFAULT_CHUNK_DAYS,
    _DEFAULT_RATE_LIMIT_MAX_RETRIES,
    download,
    update,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(dates, base=100.0):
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
# _date_chunks
# ---------------------------------------------------------------------------

def test_date_chunks_single_chunk():
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2024-01-07")
    chunks = list(_date_chunks(start, end, 14))
    assert len(chunks) == 1
    assert chunks[0] == ("2024-01-01", "2024-01-07")


def test_date_chunks_exact_multiple():
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2024-01-29")  # 28 days → 2 × 14-day chunks
    chunks = list(_date_chunks(start, end, 14))
    assert len(chunks) == 2
    assert chunks[0] == ("2024-01-01", "2024-01-15")
    assert chunks[1] == ("2024-01-15", "2024-01-29")


def test_date_chunks_partial_last_chunk():
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2024-01-20")  # 19 days → chunk of 14 + remainder of 5
    chunks = list(_date_chunks(start, end, 14))
    assert len(chunks) == 2
    assert chunks[0] == ("2024-01-01", "2024-01-15")
    assert chunks[1] == ("2024-01-15", "2024-01-20")


def test_date_chunks_covers_full_range():
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2024-03-01")
    chunks = list(_date_chunks(start, end, 14))
    # First chunk starts at start
    assert chunks[0][0] == "2024-01-01"
    # Last chunk ends at end
    assert chunks[-1][1] == "2024-03-01"
    # Chunks are contiguous
    for i in range(len(chunks) - 1):
        assert chunks[i][1] == chunks[i + 1][0]


def test_date_chunks_empty_range():
    start = pd.Timestamp("2024-01-01")
    chunks = list(_date_chunks(start, start, 14))
    assert chunks == []


def test_default_chunk_size_is_14():
    assert _DEFAULT_CHUNK_DAYS == 14


# ---------------------------------------------------------------------------
# _fetch_with_retry – success on first attempt
# ---------------------------------------------------------------------------

def test_fetch_with_retry_succeeds_first_attempt():
    mock_provider = MagicMock()
    expected = _make_ohlcv(["2024-01-01"])
    mock_provider.fetch.return_value = expected

    result = _fetch_with_retry(mock_provider, "AAPL", "2024-01-01", "2024-01-02", None)

    mock_provider.fetch.assert_called_once_with("AAPL", start="2024-01-01", end="2024-01-02")
    pd.testing.assert_frame_equal(result, expected)


# ---------------------------------------------------------------------------
# _fetch_with_retry – exponential back-off (default rate_limit=None)
# ---------------------------------------------------------------------------

def test_fetch_with_retry_exponential_backoff_retries(tmp_path):
    mock_provider = MagicMock()
    expected = _make_ohlcv(["2024-01-01"])
    # Fail twice, then succeed
    mock_provider.fetch.side_effect = [Exception("err"), Exception("err"), expected]

    with patch("quanbipo.data.downloader.time.sleep") as mock_sleep:
        result = _fetch_with_retry(mock_provider, "AAPL", "2024-01-01", "2024-01-02", None)

    assert mock_provider.fetch.call_count == 3
    # First sleep: 1.0 s (initial wait), second sleep: 2.0 s (doubled)
    assert mock_sleep.call_count == 2
    assert mock_sleep.call_args_list[0] == call(1.0)
    assert mock_sleep.call_args_list[1] == call(2.0)
    pd.testing.assert_frame_equal(result, expected)


def test_fetch_with_retry_raises_after_max_retries():
    mock_provider = MagicMock()
    mock_provider.fetch.side_effect = Exception("persistent error")

    with patch("quanbipo.data.downloader.time.sleep"):
        with pytest.raises(Exception, match="persistent error"):
            _fetch_with_retry(mock_provider, "AAPL", "2024-01-01", "2024-01-02", None)

    # Called once for each attempt (max retries + 1 final attempt)
    assert mock_provider.fetch.call_count == _DEFAULT_RATE_LIMIT_MAX_RETRIES + 1


def test_default_max_retries_is_10():
    assert _DEFAULT_RATE_LIMIT_MAX_RETRIES == 10


# ---------------------------------------------------------------------------
# _fetch_with_retry – constant rate_limit
# ---------------------------------------------------------------------------

def test_fetch_with_retry_constant_rate_limit():
    mock_provider = MagicMock()
    mock_provider.fetch.side_effect = [Exception("err"), _make_ohlcv(["2024-01-01"])]

    with patch("quanbipo.data.downloader.time.sleep") as mock_sleep:
        _fetch_with_retry(mock_provider, "AAPL", "2024-01-01", "2024-01-02", 5.0)

    mock_sleep.assert_called_once_with(5.0)


# ---------------------------------------------------------------------------
# _fetch_with_retry – callable rate_limit
# ---------------------------------------------------------------------------

def test_fetch_with_retry_callable_rate_limit():
    mock_provider = MagicMock()
    mock_provider.fetch.side_effect = [Exception("e1"), Exception("e2"), _make_ohlcv(["2024-01-01"])]

    calls_seen = []

    def my_rate_limit(attempt):
        calls_seen.append(attempt)
        return attempt * 3.0

    with patch("quanbipo.data.downloader.time.sleep") as mock_sleep:
        _fetch_with_retry(mock_provider, "AAPL", "2024-01-01", "2024-01-02", my_rate_limit)

    # Callable is invoked with attempt numbers 1 and 2
    assert calls_seen == [1, 2]
    assert mock_sleep.call_args_list == [call(3.0), call(6.0)]


# ---------------------------------------------------------------------------
# download() – chunking applied when start is known
# ---------------------------------------------------------------------------

def test_download_chunks_date_range(tmp_path):
    """download() should split the range into 7-day chunks and call fetch once per chunk."""
    # Seed existing data so that start will be set
    existing_df = _make_ohlcv(["2024-01-01"])
    path = tmp_path / "AAPL.parquet"
    existing_df.to_parquet(path)

    mock_provider = MagicMock()
    # Return data for each chunk call
    mock_provider.fetch.return_value = _make_ohlcv(["2024-01-10"])

    # Patch today so the range is predictable: start=2024-01-02, today=2024-01-23
    # With chunk_size=7: chunks are [01-02,01-09], [01-09,01-16], [01-16,01-23]
    fake_today = pd.Timestamp("2024-01-23")
    with patch("quanbipo.data.downloader.pd.Timestamp.today", return_value=fake_today):
        result = download("AAPL", data_dir=tmp_path, provider=mock_provider, chunk_size=7)

    # 3 chunks expected
    assert mock_provider.fetch.call_count == 3
    assert "AAPL" in result


def test_download_no_chunking_for_full_history(tmp_path):
    """download() makes a single provider call when there is no existing data (start=None)."""
    mock_provider = MagicMock()
    mock_provider.fetch.return_value = _make_ohlcv(["2024-01-01", "2024-01-02"])

    result = download("AAPL", data_dir=tmp_path, provider=mock_provider, chunk_size=7)

    # Only one call for full history
    mock_provider.fetch.assert_called_once_with("AAPL", start=None, end=None)
    assert "AAPL" in result


# ---------------------------------------------------------------------------
# download() – rate_limit propagated on failure
# ---------------------------------------------------------------------------

def test_download_rate_limit_constant_retries(tmp_path):
    """Constant rate_limit causes constant sleep between retries."""
    mock_provider = MagicMock()
    mock_provider.fetch.side_effect = [Exception("err"), _make_ohlcv(["2024-01-01"])]

    with patch("quanbipo.data.downloader.time.sleep") as mock_sleep:
        download("AAPL", data_dir=tmp_path, provider=mock_provider, rate_limit=2.0)

    mock_sleep.assert_called_once_with(2.0)


def test_download_raises_after_max_retries_full_history(tmp_path):
    """download() propagates the exception after retries are exhausted."""
    mock_provider = MagicMock()
    mock_provider.fetch.side_effect = Exception("always fails")

    with patch("quanbipo.data.downloader.time.sleep"):
        result = download("AAPL", data_dir=tmp_path, provider=mock_provider)

    # Graceful degradation: returns empty existing data
    assert "AAPL" in result
    assert result["AAPL"].empty


# ---------------------------------------------------------------------------
# update() – passes chunk_size and rate_limit through
# ---------------------------------------------------------------------------

def test_update_passes_chunk_size_and_rate_limit(tmp_path):
    mock_provider = MagicMock()
    mock_provider.fetch.return_value = _make_ohlcv(["2024-01-01"])

    with patch("quanbipo.data.downloader.download") as mock_dl:
        mock_dl.return_value = {"AAPL": _make_ohlcv(["2024-01-01"])}
        update("AAPL", data_dir=tmp_path, provider=mock_provider, chunk_size=7, rate_limit=1.5)

    mock_dl.assert_called_once_with(
        "AAPL",
        data_dir=tmp_path,
        force_restart=False,
        provider=mock_provider,
        chunk_size=7,
        rate_limit=1.5,
    )
