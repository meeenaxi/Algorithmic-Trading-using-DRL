"""Technical indicators used as the agent's input features.

Each function leaves the warm-up period as NaN so that the data pipeline can
drop those rows instead of feeding the agent artificial zeros.
"""

import pandas as pd


def calculate_rsi(data: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index (simple-moving-average variant), range 0-100."""
    delta = data.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    # loss == 0 means only gains in the window -> RSI is 100 by definition
    return rsi.where(loss != 0, 100.0).where(gain.notna())


def calculate_sma(data: pd.Series, window: int = 20) -> pd.Series:
    """Simple Moving Average."""
    return data.rolling(window=window).mean()


def calculate_bbands(data: pd.Series, window: int = 20, std_dev: float = 2) -> tuple:
    """Bollinger Bands.

    Returns:
        (upper_band, middle_band, lower_band) as pandas Series.
    """
    middle_band = calculate_sma(data, window)
    std = data.rolling(window=window).std()
    upper_band = middle_band + std_dev * std
    lower_band = middle_band - std_dev * std
    return upper_band, middle_band, lower_band
