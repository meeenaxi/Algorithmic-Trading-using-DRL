"""Data pipeline: download prices, engineer features, scale and split.

Run directly to build everything the training script needs:

    python data_utils.py

Downloads are cached in ``project_data/`` so the slow, rate-limited Yahoo
Finance calls only happen once.
"""

import os
import time

import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler

import technical_indicators as ti
from config import (
    BENCHMARK_PATH, BENCHMARK_TICKER, END_DATE, OUTPUT_DIR, RAW_DATA_PATH,
    START_DATE, TEST_DATA_PATH, TICKERS, TRAIN_DATA_PATH, TRAIN_TEST_SPLIT,
)

BATCH_SIZE = 10          # tickers per yfinance request
BATCH_PAUSE_SECONDS = 30  # pause between requests to avoid rate limits


def _close_prices(raw: pd.DataFrame, tickers: list) -> pd.DataFrame:
    """Extract a (date x ticker) table of closing prices from a yfinance download.

    Handles both the old flat-column and the newer MultiIndex output formats,
    and prefers 'Adj Close' when yfinance provides it.
    """
    field = 'Adj Close' if 'Adj Close' in raw.columns.get_level_values(0) else 'Close'
    prices = raw[field]
    if isinstance(prices, pd.Series):  # single ticker, flat columns
        prices = prices.to_frame(name=tickers[0])
    prices.columns = [str(c) for c in prices.columns]
    prices.index.name = 'Date'
    return prices


def download_stock_data() -> pd.DataFrame:
    """Download (or load from cache) daily prices for every ticker in TICKERS."""
    if os.path.exists(RAW_DATA_PATH):
        print(f"Loading stock data from local cache: {RAW_DATA_PATH}")
        return pd.read_csv(RAW_DATA_PATH, index_col='Date', parse_dates=True)

    print(f"Starting batched download for {len(TICKERS)} tickers...")
    batches = [TICKERS[i:i + BATCH_SIZE] for i in range(0, len(TICKERS), BATCH_SIZE)]
    chunks = []

    for i, batch in enumerate(batches, start=1):
        try:
            print(f"  Downloading batch {i}/{len(batches)} ({len(batch)} tickers)...")
            raw = yf.download(batch, start=START_DATE, end=END_DATE, progress=False)
            if raw.empty:
                raise ValueError("no data returned")
            chunks.append(_close_prices(raw, batch))
        except Exception as e:  # keep going; a few missing tickers is fine
            print(f"  FAILED batch {i}: {e}. Skipping {batch}")

        if i < len(batches):
            print(f"  Waiting {BATCH_PAUSE_SECONDS}s to avoid rate limits...")
            time.sleep(BATCH_PAUSE_SECONDS)

    if not chunks:
        print("ERROR: no stock data could be downloaded.")
        return pd.DataFrame()

    all_data = pd.concat(chunks, axis=1).dropna(axis=1, how='all')
    missing = sorted(set(TICKERS) - set(all_data.columns))
    if missing:
        print(f"  Note: {len(missing)} tickers unavailable and dropped: {missing}")

    all_data.to_csv(RAW_DATA_PATH)
    print(f"Stock data saved to '{RAW_DATA_PATH}'")
    return all_data


def download_benchmark_data() -> pd.DataFrame:
    """Download (or load from cache) the NIFTY 50 index as a one-column table."""
    if os.path.exists(BENCHMARK_PATH):
        return load_benchmark()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Downloading benchmark {BENCHMARK_TICKER}...")
    try:
        raw = yf.download(BENCHMARK_TICKER, start=START_DATE, end=END_DATE, progress=False)
        if raw.empty:
            raise ValueError("no data returned")
        benchmark = _close_prices(raw, [BENCHMARK_TICKER])
        benchmark.to_csv(BENCHMARK_PATH)
        print(f"Benchmark saved to '{BENCHMARK_PATH}'")
        return benchmark
    except Exception as e:
        print(f"ERROR downloading benchmark data: {e}")
        return pd.DataFrame()


def load_benchmark() -> pd.DataFrame:
    """Load the cached benchmark CSV.

    Also understands files written by older versions of this project, where
    yfinance's MultiIndex header produced two extra header rows.
    """
    df = pd.read_csv(BENCHMARK_PATH, index_col=0)
    df = df[pd.to_datetime(df.index, errors='coerce', format='ISO8601').notna()]  # drop stray header rows
    df.index = pd.to_datetime(df.index)
    df.index.name = 'Date'
    return df.apply(pd.to_numeric, errors='coerce').dropna(how='all').sort_index()


def create_features(all_data: pd.DataFrame) -> pd.DataFrame:
    """Compute RSI, SMA and Bollinger Bands for every stock (5 features each)."""
    print("Calculating technical indicators...")
    features = {}
    for ticker in all_data.columns:
        price = all_data[ticker]
        upper, middle, lower = ti.calculate_bbands(price)
        features[f'RSI_{ticker}'] = ti.calculate_rsi(price)
        features[f'SMA_{ticker}'] = ti.calculate_sma(price)
        features[f'BB_Upper_{ticker}'] = upper
        features[f'BB_Middle_{ticker}'] = middle
        features[f'BB_Lower_{ticker}'] = lower
    signals_df = pd.DataFrame(features, index=all_data.index)
    print(f"Engineered {signals_df.shape[1]} features.")
    return signals_df


def process_and_save_data() -> None:
    """Run the full pipeline: download -> features -> split -> scale -> save."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_data = download_stock_data()
    if all_data.empty:
        return

    signals_df = create_features(all_data)
    final_df = all_data.join(signals_df).dropna()

    # Chronological split -- never shuffle time series.
    train_size = int(len(final_df) * TRAIN_TEST_SPLIT)
    train_df = final_df.iloc[:train_size].copy()
    test_df = final_df.iloc[train_size:].copy()

    # Fit the scaler on training data only to avoid look-ahead leakage.
    signal_cols = list(signals_df.columns)
    scaler = StandardScaler().fit(train_df[signal_cols])
    train_df[signal_cols] = scaler.transform(train_df[signal_cols])
    test_df[signal_cols] = scaler.transform(test_df[signal_cols])

    train_df.to_csv(TRAIN_DATA_PATH)
    test_df.to_csv(TEST_DATA_PATH)
    print(f"Train: {train_df.index[0].date()} -> {train_df.index[-1].date()} ({len(train_df)} days)")
    print(f"Test:  {test_df.index[0].date()} -> {test_df.index[-1].date()} ({len(test_df)} days)")
    print(f"Saved to {TRAIN_DATA_PATH} and {TEST_DATA_PATH}")


if __name__ == "__main__":
    process_and_save_data()
    download_benchmark_data()
