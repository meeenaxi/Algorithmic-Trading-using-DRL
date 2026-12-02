"""Gymnasium environment for multi-asset portfolio allocation.

State:   the last ``window_length`` days of every engineered feature,
         shaped ``(n_signals, window_length, 1)``.
Action:  one non-negative score per stock. Scores are turned into portfolio
         weights; whatever the scores leave unallocated stays in cash.
Reward:  log return of the portfolio after proportional transaction costs.
"""

import os

import gymnasium as gym
import numpy as np
import pandas as pd

EPS = 1e-8


def action_to_weights(action: np.ndarray) -> np.ndarray:
    """Convert a raw agent action into valid portfolio weights.

    Returns an array of length ``n_tickers + 1`` whose first element is the
    cash weight. All weights are in [0, 1] and sum to 1.
    """
    w = np.clip(np.asarray(action, dtype=np.float64), 0, 1)
    w = np.insert(w, 0, np.clip(1 - w.sum(), 0, 1))  # leftover goes to cash
    return w / (w.sum() + EPS)


class PortfolioEnv(gym.Env):
    """Portfolio-management environment compatible with Stable-Baselines3.

    Args:
        data_df: Market data with one price column per ticker plus feature columns.
        ticker_list: Names of the price columns.
        signal_list: Names of the feature columns used as observations.
        steps: Number of trading days per episode.
        trading_cost: Proportional cost charged on turnover (0.001 = 0.1%).
        window_length: Days of history included in each observation.
        start_date_index: Fixed starting row for every episode (used for
            backtesting). If ``None``, each episode starts at a random date.
        results_dir: If set, each finished episode is written to a CSV here.
    """

    metadata = {"render_modes": []}

    def __init__(self, data_df, ticker_list, signal_list, steps=505,
                 trading_cost=0.001, window_length=5, start_date_index=None,
                 results_dir=None):
        super().__init__()
        self.tickers = list(ticker_list)
        self.signal_cols = list(signal_list)
        self.trading_cost = trading_cost
        self.window_length = window_length
        self.fixed_start = start_date_index
        self.results_dir = results_dir

        # gain[t] = price ratio from day t to day t+1; column 0 is cash (always 1).
        prices = data_df[self.tickers].values
        self.gain = np.hstack((np.ones((prices.shape[0] - 1, 1)),
                               prices[1:] / (prices[:-1] + EPS)))
        self.dates = data_df.index.values[1:]
        self.n_dates = self.dates.shape[0]
        self.n_tickers = len(self.tickers)

        self.signals = data_df[self.signal_cols].T.values[..., np.newaxis].astype(np.float32)
        self.n_signals = self.signals.shape[0]
        self.steps = min(steps, self.n_dates - self.window_length)
        if self.steps < 1:
            raise ValueError("Not enough rows in data_df for the chosen window_length.")

        self.action_space = gym.spaces.Box(low=0, high=1, shape=(self.n_tickers,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.n_signals, self.window_length, 1),
            dtype=np.float32,
        )

        self.start_date_index = None
        self.reset()

    def _observation(self, t: int) -> np.ndarray:
        return self.signals[:, t - self.window_length + 1:t + 1, :]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.info_list = []
        self.weights = np.insert(np.zeros(self.n_tickers), 0, 1.0)  # start 100% cash
        self.portfolio_value = 1.0
        self.step_number = 0

        if self.fixed_start is not None:
            self.start_date_index = self.fixed_start
        else:
            # Draw a fresh random start every episode so the agent sees many market regimes.
            self.start_date_index = int(self.np_random.integers(
                self.window_length - 1, self.n_dates - self.steps))

        return self._observation(self.start_date_index), {}

    def step(self, action):
        self.step_number += 1
        t = self.start_date_index + self.step_number - 1  # today's row; return realised t -> t+1

        w1 = action_to_weights(action)          # target weights chosen today
        y1 = self.gain[t]                       # price relatives for the next day
        w0 = self.weights                       # current (price-drifted) weights

        # Transaction cost is charged on the turnover needed to rebalance w0 -> w1.
        cost = self.trading_cost * np.abs(w1 - w0).sum()

        p0 = self.portfolio_value
        growth = np.dot(y1, w1)
        p1 = max(p0 * (1 - cost) * growth, 0.0)
        reward = float(np.log((p1 + EPS) / (p0 + EPS)))

        # After the market moves, the weights drift with relative price changes.
        self.weights = (y1 * w1) / (growth + EPS)
        self.portfolio_value = p1

        info = {
            'date': self.dates[t],
            'reward': reward,
            'portfolio_value': p1,
            'cost': cost,
            'cash_weight': w1[0],
        }
        self.info_list.append(info)

        terminated = p1 <= 0.5                       # lost half the capital
        truncated = self.step_number >= self.steps   # reached episode length

        if (terminated or truncated) and self.results_dir:
            os.makedirs(self.results_dir, exist_ok=True)
            path = os.path.join(self.results_dir, f'results_episode_{self.start_date_index}.csv')
            pd.DataFrame(self.info_list).set_index('date').to_csv(path)

        return self._observation(t + 1), reward, terminated, truncated, info
