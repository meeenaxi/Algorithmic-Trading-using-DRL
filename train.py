"""Train the PPO portfolio agent.

    python train.py                      # full run (TRAINING_TIMESTEPS from config.py)
    python train.py --timesteps 10000    # quick smoke test
"""

import argparse
import os

import pandas as pd
from stable_baselines3 import PPO

from config import (
    EPISODE_STEPS, FEATURES_DIM, MODEL_OUTPUT_DIR, MODEL_PATH, TENSORBOARD_LOG_DIR,
    TRADING_COST, TRAIN_DATA_PATH, TRAINING_TIMESTEPS, WINDOW_LENGTH,
    price_columns, signal_columns,
)
from model import CustomCNN
from portfolio_env import PortfolioEnv


def run_training(timesteps: int = TRAINING_TIMESTEPS, seed: int = 42) -> PPO:
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    print("Loading training data...")
    train_df = pd.read_csv(TRAIN_DATA_PATH, index_col='Date', parse_dates=True)
    tickers, signals = price_columns(train_df), signal_columns(train_df)

    print(f"Training environment: {len(tickers)} stocks, {len(signals)} features, "
          f"{WINDOW_LENGTH}-day window")
    train_env = PortfolioEnv(
        data_df=train_df,
        ticker_list=tickers,
        signal_list=signals,
        steps=EPISODE_STEPS,
        trading_cost=TRADING_COST,
        window_length=WINDOW_LENGTH,
    )

    policy_kwargs = dict(
        features_extractor_class=CustomCNN,
        features_extractor_kwargs=dict(features_dim=FEATURES_DIM),
    )

    try:  # TensorBoard logging is optional
        import tensorboard  # noqa: F401
        tb_log = TENSORBOARD_LOG_DIR
    except ImportError:
        tb_log = None

    model = PPO(
        "MlpPolicy",  # actor/critic MLP heads on top of the custom CNN extractor
        train_env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=seed,
        tensorboard_log=tb_log,
    )

    print(f"Training for {timesteps:,} timesteps...")
    model.learn(total_timesteps=timesteps)

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timesteps", type=int, default=TRAINING_TIMESTEPS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_training(args.timesteps, args.seed)
