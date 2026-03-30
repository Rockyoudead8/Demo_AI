from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .risk_manager import RiskConfig, RiskManager


# SRS Ref: FR10 - Backtesting
# SRS Ref: Section 7.3 - Backtesting Strategy + metrics


@dataclass(frozen=True)
class BacktestResult:
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    equity_curve: pd.Series


def _sharpe(returns: np.ndarray, eps: float = 1e-12) -> float:
    if len(returns) < 2:
        return 0.0
    mean = float(np.mean(returns))
    std = float(np.std(returns))
    if std < eps:
        return 0.0
    # Daily Sharpe approximation (interval assumed daily); annualize with sqrt(252)
    return float(np.sqrt(252.0) * (mean / std))


def _max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.maximum(peak, 1e-12)
    return float(np.max(dd))


def backtest_discrete_actions(
    prices: pd.Series,
    actions: List[int],
    initial_cash: float = 10000.0,
    risk_cfg: RiskConfig | None = None,
) -> BacktestResult:
    prices = prices.astype(float).reset_index(drop=True)
    if len(prices) != len(actions):
        raise ValueError("prices and actions must have same length")

    cash = float(initial_cash)
    shares = 0
    equity = []
    step_returns = []
    wins = 0
    trades = 0

    rm = RiskManager(risk_cfg or RiskConfig())

    for i in range(len(prices)):
        p = float(prices.iloc[i])
        pv = cash + shares * p
        rm.update_peak(pv)
        position_value = shares * p

        intervention = rm.check(current_price=p, portfolio_value=pv, position_value=position_value, cash=cash)
        act = int(actions[i])
        if intervention == "STOP_TRADING":
            act = 0
        elif intervention == "FORCE_SELL":
            act = 2
        elif intervention == "BLOCK_BUY" and act == 1:
            act = 0

        prev_pv = pv
        if act == 1 and cash >= p:
            shares += 1
            cash -= p
            trades += 1
            if shares == 1:
                rm.on_position_open(p)
        elif act == 2 and shares > 0:
            shares -= 1
            cash += p
            trades += 1
            if shares == 0:
                rm.on_position_close()

        pv = cash + shares * p
        equity.append(pv)
        r = (pv - prev_pv) / max(prev_pv, 1e-12)
        step_returns.append(r)
        if r > 0:
            wins += 1

    equity_arr = np.asarray(equity, dtype=np.float64)
    rets = np.asarray(step_returns, dtype=np.float64)
    total_return = float((equity_arr[-1] - initial_cash) / max(initial_cash, 1e-12)) if len(equity_arr) else 0.0
    win_rate = float(wins / max(1, len(step_returns)))

    return BacktestResult(
        total_return=total_return,
        sharpe_ratio=_sharpe(rets),
        max_drawdown=_max_drawdown(equity_arr),
        win_rate=win_rate,
        equity_curve=pd.Series(equity_arr),
    )


def buy_and_hold(prices: pd.Series, initial_cash: float = 10000.0) -> BacktestResult:
    prices = prices.astype(float).reset_index(drop=True)
    if len(prices) == 0:
        return BacktestResult(0.0, 0.0, 0.0, 0.0, pd.Series(dtype=float))
    shares = int(initial_cash // float(prices.iloc[0]))
    cash = initial_cash - shares * float(prices.iloc[0])
    equity = cash + shares * prices.values
    rets = np.diff(equity) / np.maximum(equity[:-1], 1e-12)
    total_return = float((equity[-1] - initial_cash) / max(initial_cash, 1e-12))
    win_rate = float(np.mean(rets > 0)) if len(rets) else 0.0
    return BacktestResult(
        total_return=total_return,
        sharpe_ratio=_sharpe(rets),
        max_drawdown=_max_drawdown(equity),
        win_rate=win_rate,
        equity_curve=pd.Series(equity),
    )

