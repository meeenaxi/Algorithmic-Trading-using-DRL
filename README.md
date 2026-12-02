# 📈 Algorithmic Trading with Deep Reinforcement Learning

**A PPO agent that learns to allocate capital across the 50 NIFTY 50 stocks and cash, trained on 9 years of Indian equity data and backtested against the index.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-4B8BBE)
![Gymnasium](https://img.shields.io/badge/Gymnasium-custom%20env-0081A5)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-Apache%202.0-green)

---

## Overview

Most "AI trading" projects predict tomorrow's price for a single stock. This project tackles the more realistic problem of **portfolio management**: every trading day, decide *how much* of the portfolio to hold in each of 50 stocks (and how much in cash), while paying transaction costs for every rebalance.

The problem is framed as a **Markov Decision Process** and solved with **Proximal Policy Optimization (PPO)**. The agent reads technical indicators through a custom **temporal CNN**:

| Component | Design |
|---|---|
| **Universe** | 50 NIFTY 50 constituents + cash |
| **Data** | Daily prices, 2015–2023, from Yahoo Finance |
| **State** | 30-day window of 250 features (RSI, SMA, Bollinger upper/middle/lower for each stock) |
| **Action** | Continuous allocation weights; any unallocated share is held in cash |
| **Reward** | Daily log return of the portfolio, **net of 0.1% transaction costs** |
| **Agent** | PPO (Stable-Baselines3) with a custom 2-layer Conv2D feature extractor |
| **Evaluation** | Out-of-sample backtest vs. the **NIFTY 50 index** and an **equal-weight** portfolio |

## Architecture

```mermaid
flowchart LR
    A[Yahoo Finance<br/>50 stocks + ^NSEI] --> B[Feature engineering<br/>RSI · SMA · Bollinger Bands]
    B --> C[Chronological 80/20 split<br/>StandardScaler fit on train only]
    C --> D[PortfolioEnv<br/>Gymnasium]
    D -- 30-day feature window --> E[CustomCNN<br/>feature extractor]
    E --> F[PPO actor-critic]
    F -- portfolio weights --> D
    F --> G[Backtest + metrics<br/>Sharpe · Sortino · Max DD]
    F --> H[Streamlit app<br/>live allocation]
```

### Environment details

- **Observation:** tensor of shape `(250 features, 30 days, 1)`. Each feature is a CNN input channel, and convolutions run along the time axis.
- **Weights:** raw actions are clipped to `[0, 1]`. Whatever the stocks don't take goes to cash, and the vector is normalized to sum to 1 (long-only, no leverage).
- **Costs:** every step charges `0.1% × turnover`, where turnover is measured against the *price-drifted* weights from the previous day. This makes the agent pay for excessive trading.
- **Episodes:** training episodes start on a random date and last about 2 years (505 trading days), so the agent sees many market regimes. An episode also ends early if the portfolio loses 50%.
- **No look-ahead:** the decision made at day *t*'s close earns the return from *t* to *t+1*, and features are scaled with statistics from the training period only.

## Project structure

```
├── config.py               # tickers, dates, paths and hyper-parameters (single source of truth)
├── data_utils.py           # download → indicators → split → scale → save
├── technical_indicators.py # RSI, SMA, Bollinger Bands
├── portfolio_env.py        # custom Gymnasium trading environment
├── model.py                # CNN feature extractor for the PPO policy
├── train.py                # trains the PPO agent
├── evaluate.py             # out-of-sample backtest, metrics and plot
├── serve_model.py          # inference: allocation for the latest day
├── app.py                  # Streamlit dashboard
├── Dockerfile              # containerised Streamlit app
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/meeenaxi/Algorithmic-Trading-using-DRL.git
cd Algorithmic-Trading-using-DRL
pip install -r requirements.txt        # or: conda env create -f environment.yml
```

**1. Build the dataset.** This downloads and caches prices in `project_data/`. It takes a few minutes because requests are batched to respect Yahoo's rate limits.
```bash
python data_utils.py
```

**2. Train the agent.** The full run is 500k timesteps. Add `--timesteps 10000` for a quick check.
```bash
python train.py
tensorboard --logdir training_outputs/logs   # optional: watch training curves
```

**3. Backtest on the held-out test period.**
```bash
python evaluate.py
```
This writes `evaluation_results.csv`, `evaluation_metrics.csv` and `final_evaluation_plot.png` to `training_outputs/`.

**4. Launch the dashboard.**
```bash
streamlit run app.py
```
The app shows the agent's recommended allocation for the latest date and can run the backtest interactively.

### Docker
```bash
docker build -t drl-portfolio .
docker run -p 8501:8501 -v "$(pwd)/project_data:/app/project_data" \
           -v "$(pwd)/training_outputs:/app/training_outputs" drl-portfolio
```
Data and models are generated artifacts and aren't baked into the image, so mount them as volumes.

## Evaluation

`evaluate.py` runs the trained agent deterministically through the test period (the last 20% of the data, roughly 2022–2023). It reports these metrics for the agent, the NIFTY 50 index and an equal-weight buy-and-hold portfolio:

| Metric | What it tells you |
|---|---|
| Total Return / CAGR | Raw and annualised growth |
| Annual Volatility | Risk taken |
| Sharpe / Sortino Ratio | Return per unit of total / downside risk |
| Max Drawdown | Worst peak-to-trough loss |
| Calmar Ratio | CAGR relative to max drawdown |

<!-- After training, add your results here, e.g.:
![Backtest](training_outputs/final_evaluation_plot.png)
-->

## Limitations & future work

- **Survivorship bias:** the universe is today's NIFTY 50 list applied back to 2015.
- **Single train/test split:** walk-forward validation would give a more robust estimate.
- **Features:** add returns, volume, volatility and macro signals, and try attention or LSTM extractors.
- **Algorithms:** compare PPO with SAC, TD3 and A2C, and with classical baselines (mean-variance, risk parity).
- **Reward shaping:** try risk-adjusted rewards such as differential Sharpe ratio or drawdown penalties.

## References

- Jiang, Xu & Liang (2017), *A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem.* [arXiv:1706.10059](https://arxiv.org/abs/1706.10059)
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/)

## License

Released under the [Apache 2.0 License](LICENSE).

> ⚠️ This is a research/educational project and **not financial advice**.
