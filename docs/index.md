# quanbipo

**quanbipo** is a Python library for Quantitative Analysis, Fundamental
Analysis, Technical Analysis and everything in between.

## Features

- Download daily OHLCV market data for any list of stock tickers (NYSE,
  ASX, SGX, …) using Yahoo Finance (hot-swappable provider architecture)
- Resume interrupted downloads; delta-update via cronjob
- Rich set of technical indicators: SMA, EMA, MACD, RSI, Bollinger Bands,
  ATR, Stochastic, Williams %R, OBV, VWAP, CMF, TRIX, Aroon, Parabolic
  SAR, Heikin Ashi, and more

## Quick Start

```python
from quanbipo.data import download
from quanbipo.analysis import sma, rsi

# Download historical data
data = download(["nyse:qqq", "asx:ivv"])
close = data["nyse:qqq"]["Close"]

# Calculate indicators
print(sma(close, 50).tail())
print(rsi(close, 14).tail())
```
