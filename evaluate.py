"""Backtest the trained agent on the held-out test period.

Compares the agent against the NIFTY 50 index and an equal-weight portfolio
of the same stocks, prints a metrics table and saves a performance plot.

    python evaluate.py
"""

import os

import matplotlib
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from config import (
    METRICS_PATH, MODEL_OUTPUT_DIR, MODEL_PATH, PLOT_PATH, RESULTS_PATH,
    TEST_DATA_PATH, TRADING_COST, TRADING_DAYS_PER_YEAR, WINDOW_LENGTH,
    price_columns, signal_columns,
)
from data_utils import download_benchmark_data
from portfolio_env import PortfolioEnv


def performance_metrics(values: pd.Series) -> dict:
    """Standard performance statistics for a normalised equity curve."""
    returns = values.pct_change().dropna()
    years = len(returns) / TRADING_DAYS_PER_YEAR
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    downside = returns[returns < 0].std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    drawdown = values / values.cummax() - 1
    total = values.iloc[-1] / values.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    return {
        'Total Return': total,
        'CAGR': cagr,
        'Annual Volatility': ann_vol,
        'Sharpe Ratio': returns.mean() / returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR) if returns.std() > 0 else np.nan,
        'Sortino Ratio': returns.mean() * TRADING_DAYS_PER_YEAR / downside if downside > 0 else np.nan,
        'Max Drawdown': drawdown.min(),
        'Calmar Ratio': cagr / abs(drawdown.min()) if drawdown.min() < 0 else np.nan,
    }


def run_agent_backtest(model, test_df):
    """Roll the agent deterministically through the whole test set."""
    env = PortfolioEnv(
        data_df=test_df,
        ticker_list=price_columns(test_df),
        signal_list=signal_columns(test_df),
        window_length=WINDOW_LENGTH,
        trading_cost=TRADING_COST,
        start_date_index=WINDOW_LENGTH - 1,
        steps=len(test_df),  # capped internally to the available days
    )
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    results = pd.DataFrame(env.info_list).set_index('date')
    results.index = pd.to_datetime(results.index)
    return results


def run_clean_evaluation(show_plot: bool = True):
    """Run the backtest, save results/metrics/plot and return (results, metrics)."""
    if not show_plot:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    print("Loading test data and trained model...")
    test_df = pd.read_csv(TEST_DATA_PATH, index_col='Date', parse_dates=True)
    model = PPO.load(MODEL_PATH)

    print("Running backtest...")
    results = run_agent_backtest(model, test_df)
    start, end = results.index[0], results.index[-1]
    anchor = test_df.index[test_df.index.get_loc(start) - 1]  # day before first return

    # Equal-weight buy-and-hold of the same stocks (no rebalancing).
    prices = test_df[price_columns(test_df)].loc[anchor:end]
    equal_weight = (prices / prices.iloc[0]).mean(axis=1)

    curves = {'DRL Agent (PPO)': pd.concat([pd.Series([1.0], index=[anchor]),
                                            results['portfolio_value']]),
              'Equal Weight': equal_weight}

    benchmark = download_benchmark_data()
    if not benchmark.empty:
        nifty = benchmark.iloc[:, 0].reindex(prices.index, method='ffill').bfill()
        curves['NIFTY 50'] = nifty / nifty.iloc[0]
        results['benchmark_value'] = curves['NIFTY 50'].reindex(results.index).values
    else:
        print("Benchmark unavailable -- comparing against equal weight only.")
    results['equal_weight_value'] = equal_weight.reindex(results.index).values

    metrics = pd.DataFrame({name: performance_metrics(v) for name, v in curves.items()})
    results.to_csv(RESULTS_PATH)
    metrics.to_csv(METRICS_PATH)

    print(f"\nBacktest {anchor.date()} -> {end.date()}")
    print(metrics.round(3).to_string())
    print(f"\nResults saved to {RESULTS_PATH} and {METRICS_PATH}")

    fig, ax = plt.subplots(figsize=(13, 6))
    styles = {'DRL Agent (PPO)': dict(lw=2.2, color='#1f4e9c'),
              'NIFTY 50': dict(lw=1.6, color='#e07b1a', ls='--'),
              'Equal Weight': dict(lw=1.4, color='#6b6b6b', ls=':')}
    for name, values in curves.items():
        ax.plot(values.index, values.values, label=name, **styles[name])
    ax.set_title('DRL Agent vs. Benchmarks on the Test Period')
    ax.set_ylabel('Portfolio value (start = 1.0)')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"Plot saved to {PLOT_PATH}")
    if show_plot:
        plt.show()
    plt.close(fig)
    return results, metrics


if __name__ == "__main__":
    run_clean_evaluation()
