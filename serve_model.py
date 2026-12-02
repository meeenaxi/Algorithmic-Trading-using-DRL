"""Inference helper: get the agent's recommended allocation for the latest day."""

import pandas as pd
from stable_baselines3 import PPO

from config import MODEL_PATH, WINDOW_LENGTH, price_columns, signal_columns
from portfolio_env import PortfolioEnv, action_to_weights

_model = None


def load_trained_model() -> PPO:
    """Load the trained PPO model once and cache it."""
    global _model
    if _model is None:
        _model = PPO.load(MODEL_PATH)
    return _model


def get_allocation_for_latest_row(df: pd.DataFrame) -> pd.DataFrame:
    """Recommend portfolio weights using the most recent WINDOW_LENGTH days of ``df``.

    ``df`` must be in the same processed format as ``project_data/test_data_scaled.csv``
    (price columns + scaled feature columns).

    Returns:
        DataFrame with columns ``Asset`` and ``Weight`` (cash first), sorted by weight.
    """
    if len(df) < WINDOW_LENGTH + 1:
        raise ValueError(f"Need at least {WINDOW_LENGTH + 1} rows, got {len(df)}.")

    tickers = price_columns(df)
    env = PortfolioEnv(
        data_df=df,
        ticker_list=tickers,
        signal_list=signal_columns(df),
        window_length=WINDOW_LENGTH,
        start_date_index=len(df) - 1,  # observation ends on the latest row
        steps=1,
    )
    obs = env._observation(len(df) - 1)
    action, _ = load_trained_model().predict(obs, deterministic=True)
    weights = action_to_weights(action)

    allocation = pd.DataFrame({'Asset': ['CASH'] + tickers, 'Weight': weights})
    return allocation.sort_values('Weight', ascending=False, ignore_index=True)
