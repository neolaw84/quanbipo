"""Tests for technical analysis indicators."""

import numpy as np
import pandas as pd
import pytest

from quanbipo.analysis.technical import (
    sma,
    ema,
    macd,
    rsi,
    bollinger_bands,
    atr,
    stochastic,
    williams_r,
    obv,
    vwap,
    trix,
    aroon,
    awesome_oscillator,
    cmf,
    parabolic_sar,
    heikin_ashi,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def price_series():
    """Synthetic closing price series."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    prices = 100 + np.random.randn(60).cumsum()
    return pd.Series(prices, index=dates)


@pytest.fixture
def ohlcv(price_series):
    """Synthetic OHLCV DataFrame derived from the price series."""
    close = price_series
    high = close + abs(np.random.randn(len(close))) * 0.5
    low = close - abs(np.random.randn(len(close))) * 0.5
    open_ = close.shift(1).fillna(close)
    volume = pd.Series(
        np.random.randint(500_000, 2_000_000, len(close)), index=close.index
    )
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}
    )


# ---------------------------------------------------------------------------
# Trend indicators
# ---------------------------------------------------------------------------

def test_sma_length(price_series):
    result = sma(price_series, 10)
    assert len(result) == len(price_series)


def test_sma_values(price_series):
    result = sma(price_series, 5)
    # After warm-up NaNs the value should equal the arithmetic mean of the window
    assert not np.isnan(result.iloc[4])
    expected = price_series.iloc[:5].mean()
    assert abs(result.iloc[4] - expected) < 1e-9


def test_ema_length(price_series):
    result = ema(price_series, 10)
    assert len(result) == len(price_series)


def test_ema_no_nans_after_period(price_series):
    result = ema(price_series, 10)
    # ewm with adjust=False produces values from index 0
    assert not result.isna().any()


def test_macd_columns(price_series):
    result = macd(price_series)
    assert set(result.columns) == {"macd", "signal", "histogram"}


def test_macd_histogram_equals_diff(price_series):
    result = macd(price_series)
    diff = result["macd"] - result["signal"]
    pd.testing.assert_series_equal(result["histogram"], diff, check_names=False)


def test_trix_length(price_series):
    result = trix(price_series, 5)
    assert len(result) == len(price_series)


def test_aroon_columns(ohlcv):
    result = aroon(ohlcv["High"], ohlcv["Low"])
    assert "aroon_up" in result.columns
    assert "aroon_down" in result.columns


def test_aroon_range(ohlcv):
    result = aroon(ohlcv["High"], ohlcv["Low"]).dropna()
    assert (result["aroon_up"] >= 0).all() and (result["aroon_up"] <= 100).all()
    assert (result["aroon_down"] >= 0).all() and (result["aroon_down"] <= 100).all()


def test_parabolic_sar_length(ohlcv):
    result = parabolic_sar(ohlcv["High"], ohlcv["Low"])
    assert len(result) == len(ohlcv)


# ---------------------------------------------------------------------------
# Momentum oscillators
# ---------------------------------------------------------------------------

def test_rsi_range(price_series):
    result = rsi(price_series, 14).dropna()
    assert (result >= 0).all() and (result <= 100).all()


def test_stochastic_columns(ohlcv):
    result = stochastic(ohlcv["High"], ohlcv["Low"], ohlcv["Close"])
    assert "%K" in result.columns and "%D" in result.columns


def test_stochastic_k_range(ohlcv):
    result = stochastic(ohlcv["High"], ohlcv["Low"], ohlcv["Close"]).dropna()
    assert (result["%K"] >= 0).all() and (result["%K"] <= 100).all()


def test_williams_r_range(ohlcv):
    result = williams_r(ohlcv["High"], ohlcv["Low"], ohlcv["Close"]).dropna()
    assert (result >= -100).all() and (result <= 0).all()


def test_awesome_oscillator_length(ohlcv):
    result = awesome_oscillator(ohlcv["High"], ohlcv["Low"])
    assert len(result) == len(ohlcv)


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------

def test_bollinger_bands_columns(price_series):
    result = bollinger_bands(price_series)
    assert set(result.columns) == {"middle", "upper", "lower"}


def test_bollinger_bands_upper_gt_lower(price_series):
    result = bollinger_bands(price_series).dropna()
    assert (result["upper"] > result["lower"]).all()


def test_atr_positive(ohlcv):
    result = atr(ohlcv["High"], ohlcv["Low"], ohlcv["Close"]).dropna()
    assert (result > 0).all()


# ---------------------------------------------------------------------------
# Volume & Price Confirmation
# ---------------------------------------------------------------------------

def test_obv_length(ohlcv):
    result = obv(ohlcv["Close"], ohlcv["Volume"])
    assert len(result) == len(ohlcv)


def test_vwap_length(ohlcv):
    result = vwap(ohlcv["High"], ohlcv["Low"], ohlcv["Close"], ohlcv["Volume"])
    assert len(result) == len(ohlcv)


def test_cmf_range(ohlcv):
    result = cmf(ohlcv["High"], ohlcv["Low"], ohlcv["Close"], ohlcv["Volume"]).dropna()
    assert (result >= -1).all() and (result <= 1).all()


# ---------------------------------------------------------------------------
# Alternative charting methods
# ---------------------------------------------------------------------------

def test_heikin_ashi_columns(ohlcv):
    result = heikin_ashi(ohlcv["Open"], ohlcv["High"], ohlcv["Low"], ohlcv["Close"])
    assert set(result.columns) == {"HA_Open", "HA_High", "HA_Low", "HA_Close"}


def test_heikin_ashi_high_gte_low(ohlcv):
    result = heikin_ashi(ohlcv["Open"], ohlcv["High"], ohlcv["Low"], ohlcv["Close"])
    assert (result["HA_High"] >= result["HA_Low"]).all()
