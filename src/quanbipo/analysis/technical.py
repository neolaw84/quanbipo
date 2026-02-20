"""Technical analysis indicators."""

from typing import Tuple
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Trend Indicators
# ---------------------------------------------------------------------------

def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average.

    Args:
        series: Price series (typically ``Close``).
        period: Lookback window in bars.

    Returns:
        SMA series with the same index as *series*.
    """
    return series.rolling(window=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average.

    Args:
        series: Price series.
        period: Lookback period.

    Returns:
        EMA series.
    """
    return series.ewm(span=period, adjust=False).mean()


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Moving Average Convergence Divergence.

    Args:
        series: Price series.
        fast: Fast EMA period.
        slow: Slow EMA period.
        signal: Signal EMA period.

    Returns:
        DataFrame with columns ``macd``, ``signal``, and ``histogram``.
    """
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "histogram": histogram},
        index=series.index,
    )


def trix(series: pd.Series, period: int = 15) -> pd.Series:
    """Triple Exponential Moving Average (TRIX).

    Returns the 1-period percentage rate of change of a triple-smoothed EMA.

    Args:
        series: Price series.
        period: EMA smoothing period.

    Returns:
        TRIX series (percent change).
    """
    ema1 = ema(series, period)
    ema2 = ema(ema1, period)
    ema3 = ema(ema2, period)
    return ema3.pct_change() * 100


def aroon(high: pd.Series, low: pd.Series, period: int = 25) -> pd.DataFrame:
    """Aroon Indicator.

    Args:
        high: High price series.
        low: Low price series.
        period: Lookback period.

    Returns:
        DataFrame with columns ``aroon_up`` and ``aroon_down``.
    """
    aroon_up = high.rolling(period + 1).apply(
        lambda x: (period - x[::-1].argmax()) / period * 100, raw=True
    )
    aroon_down = low.rolling(period + 1).apply(
        lambda x: (period - x[::-1].argmin()) / period * 100, raw=True
    )
    return pd.DataFrame(
        {"aroon_up": aroon_up, "aroon_down": aroon_down}, index=high.index
    )


def parabolic_sar(
    high: pd.Series,
    low: pd.Series,
    af_start: float = 0.02,
    af_step: float = 0.02,
    af_max: float = 0.20,
) -> pd.Series:
    """Parabolic SAR.

    Args:
        high: High price series.
        low: Low price series.
        af_start: Starting acceleration factor.
        af_step: Step increment for the acceleration factor.
        af_max: Maximum acceleration factor.

    Returns:
        Parabolic SAR series.
    """
    highs = high.values
    lows = low.values
    n = len(highs)
    sar = np.full(n, np.nan)
    if n < 2:
        return pd.Series(sar, index=high.index)

    bull = True
    af = af_start
    ep = highs[0]
    sar[0] = lows[0]

    for i in range(1, n):
        prev_sar = sar[i - 1]
        if bull:
            sar[i] = prev_sar + af * (ep - prev_sar)
            sar[i] = min(sar[i], lows[i - 1], lows[max(i - 2, 0)])
            if lows[i] < sar[i]:
                bull = False
                sar[i] = ep
                ep = lows[i]
                af = af_start
            else:
                if highs[i] > ep:
                    ep = highs[i]
                    af = min(af + af_step, af_max)
        else:
            sar[i] = prev_sar - af * (prev_sar - ep)
            sar[i] = max(sar[i], highs[i - 1], highs[max(i - 2, 0)])
            if highs[i] > sar[i]:
                bull = True
                sar[i] = ep
                ep = highs[i]
                af = af_start
            else:
                if lows[i] < ep:
                    ep = lows[i]
                    af = min(af + af_step, af_max)

    return pd.Series(sar, index=high.index)


# ---------------------------------------------------------------------------
# Momentum Oscillators
# ---------------------------------------------------------------------------

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index.

    Args:
        series: Price series.
        period: Lookback period.

    Returns:
        RSI series (0–100).
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
) -> pd.DataFrame:
    """Stochastic Oscillator.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series.
        k_period: %K lookback period.
        d_period: %D smoothing period.

    Returns:
        DataFrame with columns ``%K`` and ``%D``.
    """
    lowest_low = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = k.rolling(d_period).mean()
    return pd.DataFrame({"%K": k, "%D": d}, index=close.index)


def williams_r(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Williams %R.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series.
        period: Lookback period.

    Returns:
        Williams %R series (−100 to 0).
    """
    highest_high = high.rolling(period).max()
    lowest_low = low.rolling(period).min()
    return -100 * (highest_high - close) / (highest_high - lowest_low).replace(0, np.nan)


def awesome_oscillator(high: pd.Series, low: pd.Series) -> pd.Series:
    """Awesome Oscillator (AO).

    Args:
        high: High price series.
        low: Low price series.

    Returns:
        AO series.
    """
    midpoint = (high + low) / 2
    return midpoint.rolling(5).mean() - midpoint.rolling(34).mean()


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------

def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Bollinger Bands.

    Args:
        series: Price series.
        period: SMA lookback period.
        num_std: Number of standard deviations for the bands.

    Returns:
        DataFrame with columns ``middle``, ``upper``, ``lower``.
    """
    middle = sma(series, period)
    std = series.rolling(period).std()
    return pd.DataFrame(
        {
            "middle": middle,
            "upper": middle + num_std * std,
            "lower": middle - num_std * std,
        },
        index=series.index,
    )


def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average True Range.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series.
        period: Lookback period.

    Returns:
        ATR series.
    """
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()


# ---------------------------------------------------------------------------
# Volume & Price Confirmation
# ---------------------------------------------------------------------------

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume.

    Args:
        close: Close price series.
        volume: Volume series.

    Returns:
        OBV series.
    """
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


def vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """Volume Weighted Average Price.

    Computed as a cumulative VWAP from the start of the provided series.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series.
        volume: Volume series.

    Returns:
        VWAP series.
    """
    typical_price = (high + low + close) / 3
    cumulative_tp_vol = (typical_price * volume).cumsum()
    cumulative_vol = volume.cumsum()
    return cumulative_tp_vol / cumulative_vol.replace(0, np.nan)


def cmf(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 20,
) -> pd.Series:
    """Chaikin Money Flow.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series.
        volume: Volume series.
        period: Lookback period.

    Returns:
        CMF series (−1 to 1).
    """
    hl_range = (high - low).replace(0, np.nan)
    mf_multiplier = ((close - low) - (high - close)) / hl_range
    mf_volume = mf_multiplier * volume
    return mf_volume.rolling(period).sum() / volume.rolling(period).sum().replace(0, np.nan)


# ---------------------------------------------------------------------------
# Alternative Charting Methods
# ---------------------------------------------------------------------------

def heikin_ashi(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.DataFrame:
    """Heikin Ashi candles.

    Args:
        open_: Open price series.
        high: High price series.
        low: Low price series.
        close: Close price series.

    Returns:
        DataFrame with columns ``HA_Open``, ``HA_High``, ``HA_Low``,
        ``HA_Close``.
    """
    ha_close = (open_ + high + low + close) / 4
    ha_close_vals = ha_close.values
    open_vals = open_.values
    close_vals = close.values
    n = len(open_vals)
    ha_open_vals = np.empty(n)
    ha_open_vals[0] = (open_vals[0] + close_vals[0]) / 2
    for i in range(1, n):
        ha_open_vals[i] = (ha_open_vals[i - 1] + ha_close_vals[i - 1]) / 2
    ha_open = pd.Series(ha_open_vals, index=open_.index)
    ha_high = pd.concat([high, ha_open, ha_close], axis=1).max(axis=1)
    ha_low = pd.concat([low, ha_open, ha_close], axis=1).min(axis=1)
    return pd.DataFrame(
        {
            "HA_Open": ha_open,
            "HA_High": ha_high,
            "HA_Low": ha_low,
            "HA_Close": ha_close,
        },
        index=open_.index,
    )
