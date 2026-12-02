"""Central configuration for the DRL portfolio-allocation project.

Every script imports its settings from here, so changing the universe,
date range or training budget only needs to happen in one place.
"""

# --- Universe -------------------------------------------------------------
# Constituents of the NIFTY 50 index (Yahoo Finance tickers).
TICKERS = [
    'ADANIENT.NS', 'ADANIPORTS.NS', 'APOLLOHOSP.NS', 'ASIANPAINT.NS', 'AXISBANK.NS',
    'BAJAJ-AUTO.NS', 'BAJFINANCE.NS', 'BAJAJFINSV.NS', 'BPCL.NS', 'BHARTIARTL.NS',
    'BRITANNIA.NS', 'CIPLA.NS', 'COALINDIA.NS', 'DIVISLAB.NS', 'DRREDDY.NS',
    'EICHERMOT.NS', 'GRASIM.NS', 'HCLTECH.NS', 'HDFCBANK.NS', 'HDFCLIFE.NS',
    'HEROMOTOCO.NS', 'HINDALCO.NS', 'HINDUNILVR.NS', 'ICICIBANK.NS', 'ITC.NS',
    'INDUSINDBK.NS', 'INFY.NS', 'JSWSTEEL.NS', 'KOTAKBANK.NS', 'LTIM.NS', 'LT.NS',
    'M&M.NS', 'MARUTI.NS', 'NTPC.NS', 'NESTLEIND.NS', 'ONGC.NS', 'POWERGRID.NS',
    'RELIANCE.NS', 'SBILIFE.NS', 'SBIN.NS', 'SUNPHARMA.NS', 'TCS.NS', 'TATACONSUM.NS',
    'TATAMOTORS.NS', 'TATASTEEL.NS', 'TECHM.NS', 'TITAN.NS', 'ULTRACEMCO.NS',
    'UPL.NS', 'WIPRO.NS',
]
BENCHMARK_TICKER = '^NSEI'  # NIFTY 50 index

# --- Data -----------------------------------------------------------------
START_DATE = '2015-01-01'
END_DATE = '2023-12-31'
TRAIN_TEST_SPLIT = 0.80  # chronological split: first 80% train, last 20% test

OUTPUT_DIR = 'project_data'
RAW_DATA_PATH = f'{OUTPUT_DIR}/stock_prices.csv'
BENCHMARK_PATH = f'{OUTPUT_DIR}/benchmark_data.csv'
TRAIN_DATA_PATH = f'{OUTPUT_DIR}/train_data_scaled.csv'
TEST_DATA_PATH = f'{OUTPUT_DIR}/test_data_scaled.csv'

# --- Model / outputs ------------------------------------------------------
MODEL_OUTPUT_DIR = 'training_outputs'
MODEL_PATH = f'{MODEL_OUTPUT_DIR}/ppo_portfolio_model.zip'
TENSORBOARD_LOG_DIR = f'{MODEL_OUTPUT_DIR}/logs/'
RESULTS_PATH = f'{MODEL_OUTPUT_DIR}/evaluation_results.csv'
METRICS_PATH = f'{MODEL_OUTPUT_DIR}/evaluation_metrics.csv'
PLOT_PATH = f'{MODEL_OUTPUT_DIR}/final_evaluation_plot.png'

# --- Environment / training hyper-parameters ------------------------------
WINDOW_LENGTH = 30          # days of history the agent sees in each observation
EPISODE_STEPS = 505         # trading days per training episode (~2 years)
TRADING_COST = 0.001        # 0.1% proportional transaction cost
TRAINING_TIMESTEPS = 500_000
FEATURES_DIM = 128          # output size of the CNN feature extractor
TRADING_DAYS_PER_YEAR = 252


def price_columns(df):
    """Return the tickers from TICKERS that are actually present in ``df``.

    Some tickers can fail to download (delisted / renamed), so scripts should
    use this instead of assuming all 50 tickers are available.
    """
    return [t for t in TICKERS if t in df.columns]


def signal_columns(df):
    """Return every non-price column of ``df`` (the engineered features)."""
    prices = set(price_columns(df))
    return [c for c in df.columns if c not in prices]
