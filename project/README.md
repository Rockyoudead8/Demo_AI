## Intelligent Stock Trading System (RL + Sentiment)

This project implements the SRS-defined end-to-end pipeline:

**Stock Data (API + CSV fallback) → Technical Indicators → Sentiment Analysis (FinBERT) → RL Environment (Gymnasium) → RL Agents → Ensemble Engine → Risk Management → Streamlit Dashboard**

### Setup

1. Create and activate a Python environment (Python 3.10+ recommended).
2. Install dependencies:

```bash
pip install -r project/requirements.txt
```

3. Set NewsAPI key (required for sentiment):

```bash
export NEWSAPI_KEY="your_newsapi_key"
```

### Project Structure (matches required structure)

```
project/
├── data/                 # CSV cache for API fallback
├── models/               # Saved RL models
├── config/
│   └── config.yaml       # All parameters (no hardcoding)
├── logs/
└── src/
    ├── app.py            # Streamlit dashboard
    ├── backtest.py       # Backtesting + Buy&Hold baseline
    ├── data_loader.py    # yfinance + CSV fallback, multi-stock
    ├── ddqn.py           # Custom Double DQN implementation
    ├── ensemble.py       # Weighted voting
    ├── env.py            # Gymnasium environment (Discrete 0/1/2)
    ├── features.py       # RSI/MACD/EMA/BBands/ATR
    ├── risk_manager.py   # stop-loss, drawdown, position constraints
    ├── sentiment.py      # NewsAPI + FinBERT sentiment [-1,1]
    ├── train_dqn.py      # SB3 DQN + custom DDQN training
    ├── train_ppo.py      # PPO (primary) + A2C + DDPG training
    └── utils.py          # config/logging/cache utilities
```

### How this maps to the SRS (key requirements)

- **FR1 (Load Stock Data)**: `src/data_loader.py` (yfinance + CSV fallback, multi-stock)
- **FR2 (Technical Indicators)**: `src/features.py` (RSI, MACD, EMA12/26, Bollinger, ATR)
- **FR3 (Fetch News Headlines)**: `src/sentiment.py` (NewsAPI)
- **FR4 (Sentiment Analysis)**: `src/sentiment.py` (FinBERT, normalized score in [-1, +1])
- **FR5 (State Vector)**: `src/env.py` builds a 9D state per SRS DFD:
  `[close, rsi, macd, ema_12, ema_26, bb_high, bb_low, atr, sentiment]`
- **FR6 (Gymnasium Env)**: `src/env.py` (Discrete actions 0=Hold,1=Buy,2=Sell)
- **FR7 (Train RL Agents)**:
  - PPO/A2C/DDPG: `src/train_ppo.py` (stable-baselines3)
  - DQN: `src/train_dqn.py` (stable-baselines3)
  - **Double DQN (custom)**: `src/ddqn.py` + `src/train_dqn.py`
- **FR8 (Ensemble Prediction)**: `src/ensemble.py` (weighted voting)
- **FR9 (Risk Management)**: `src/risk_manager.py` (+ env overtrading penalty)
- **FR10 (Backtesting)**: `src/backtest.py` (Total return, Sharpe, Max DD, Win rate)
- **FR11 (Dashboard)**: `src/app.py` (Streamlit + Plotly candlesticks)
- **FR12 (Model Persistence)**: `project/models/` (SB3 `.zip`, custom DDQN `.pt/.json`)
- **FR13 (Multi-stock)**: `config/config.yaml` + `data_loader.py` + dashboard selector
- **FR14 (Alerts)**: Config stub is present in `config.yaml` (basic method reserved; extend as needed)

Non-functional requirements:
- **NFR1 (Inference <500ms target)**: sentiment caching + lightweight ensemble voting
- **NFR3 (Reliability)**: API failure → CSV fallback (`data_loader.py`)
- **NFR6 (Maintainability)**: modular components + config-driven
- **NFR7 (Security)**: API key via environment variables only
- **NFR8 (Portability)**: Docker-ready dependency list (add Dockerfile if needed)
- **NFR9 (Freshness)**: sentiment cache TTL (default 60 minutes)

### Train Models (100k timesteps default)

Train DQN + custom Double DQN:

```bash
python -m project.src.train_dqn --config project/config/config.yaml --symbol RELIANCE.NS
```

Train PPO (primary) + A2C + DDPG:

```bash
python -m project.src.train_ppo --config project/config/config.yaml --symbol RELIANCE.NS
```

Models will be saved to `project/models/`.

### Run Dashboard

```bash
streamlit run project/src/app.py
```

### Custom Double DQN (what’s custom)

`src/ddqn.py` implements Double DQN with:
- **Experience replay** (`ReplayBuffer`)
- **Target network** (`q_target`)
- **Double DQN update**:
  - action selection with online network: \(a^*=\arg\max_a Q_{online}(s',a)\)
  - evaluation with target network: \(Q_{target}(s',a^*)\)

This reduces the overestimation bias found in vanilla DQN.

