# Installation & Usage

## Installation

```bash
pip install quanbipo
```

For development:

```bash
git clone https://github.com/neolaw84/quanbipo.git
cd quanbipo
pip install -e .[dev]
```

## Downloading Market Data

```python
from quanbipo.data import download, update

# Download full history for a list of tickers
data = download(["nyse:qqq", "asx:ivv", "asx:a200", "sgx:o39"])

# Access the DataFrame for a single ticker
df = data["nyse:qqq"]
print(df.tail())

# Delta-update (resume from last downloaded date) – ideal for cronjobs
update(["nyse:qqq", "asx:ivv"])
```

Data is cached as Parquet files in the `data/` directory (configurable via
the `QUANBIPO_DATA_DIR` environment variable).  If a download is
interrupted, the next call to `download()` or `update()` automatically
resumes from the last available date.  Pass `force_restart=True` to
re-download from the beginning.

## Using a Custom Data Provider

```python
from quanbipo.data.providers.base import BaseProvider
from quanbipo.data import download
import pandas as pd

class MyProvider(BaseProvider):
    def fetch(self, ticker, start=None, end=None):
        # ... your implementation ...
        return pd.DataFrame(...)

data = download("AAPL", provider=MyProvider())
```

## Technical Indicators

```python
from quanbipo.analysis import sma, ema, macd, rsi, bollinger_bands

close = data["nyse:qqq"]["Close"]

# Moving averages
print(sma(close, 50))
print(ema(close, 20))

# MACD
result = macd(close)
print(result[["macd", "signal", "histogram"]].tail())

# RSI
print(rsi(close, 14).tail())

# Bollinger Bands
bands = bollinger_bands(close)
print(bands.tail())
```
