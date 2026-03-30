from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


# SRS Ref: FR5 - Build State Vector (9D per SRS DFD)
# SRS Ref: FR6 - Initialize RL Environment (Gymnasium)
# SRS Ref: Section 3.4 - Trading Environment (RL Gym)
#
# Observation (9D):
# [close, rsi, macd, ema_12, ema_26, bb_high, bb_low, atr, sentiment]
#
# Action space:
# 0 = Hold, 1 = Buy, 2 = Sell


@dataclass
class EnvConfig:
    initial_cash: float = 10000.0
    max_position_fraction: float = 0.10
    max_trades_per_day: int = 5
    overtrading_penalty: float = 0.001
    hold_trend_reward: float = 0.0005
    risk_penalty_lambda: float = 0.00001


class StockTradingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        sentiment_scores: np.ndarray,
        cfg: Optional[EnvConfig] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.df = df.reset_index(drop=True).copy()
        self.sentiments = np.asarray(sentiment_scores, dtype=np.float32)
        if len(self.sentiments) != len(self.df):
            raise ValueError("sentiment_scores length must match df length")
        self.cfg = cfg or EnvConfig()
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)

        self.current_step = 0
        self.cash = float(self.cfg.initial_cash)
        self.shares = 0
        self.entry_price: Optional[float] = None
        self.peak_value = float(self.cfg.initial_cash)
        self.trades_today = 0

    def _row(self) -> pd.Series:
        return self.df.iloc[self.current_step]

    def _price(self) -> float:
        return float(self._row()["Close"])

    def _portfolio_value(self, price: Optional[float] = None) -> float:
        p = float(price if price is not None else self._price())
        return float(self.cash + self.shares * p)

    def _get_obs(self) -> np.ndarray:
        r = self._row()
        obs = np.array(
            [
                float(r["Close"]),
                float(r["rsi"]),
                float(r["macd"]),
                float(r["ema_12"]),
                float(r["ema_26"]),
                float(r["bb_high"]),
                float(r["bb_low"]),
                float(r["atr"]),
                float(self.sentiments[self.current_step]),
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.current_step = 0
        self.cash = float(self.cfg.initial_cash)
        self.shares = 0
        self.entry_price = None
        self.peak_value = float(self.cfg.initial_cash)
        self.trades_today = 0
        return self._get_obs(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        prev_price = self._price()
        prev_value = self._portfolio_value(prev_price)

        info: Dict[str, Any] = {}
        traded = False

        # Position sizing constraint: max shares such that position value <= max_position_fraction * portfolio value
        max_position_value = self.cfg.max_position_fraction * prev_value
        max_shares_allowed = int(max_position_value // max(prev_price, 1e-9))

        if action == 1:  # Buy
            if self.shares < max_shares_allowed and self.cash >= prev_price:
                self.shares += 1
                self.cash -= prev_price
                traded = True
                if self.entry_price is None:
                    self.entry_price = prev_price
        elif action == 2:  # Sell
            if self.shares > 0:
                self.shares -= 1
                self.cash += prev_price
                traded = True
                if self.shares == 0:
                    self.entry_price = None

        if traded:
            self.trades_today += 1

        # Advance time
        self.current_step += 1
        terminated = self.current_step >= (len(self.df) - 1)
        truncated = False

        cur_price = self._price()
        cur_value = self._portfolio_value(cur_price)
        self.peak_value = max(self.peak_value, cur_value)

        # Reward components:
        # - portfolio value change
        # - penalty for overtrading
        # - small reward for holding trend (if price increased and we held shares, or decreased and we stayed in cash)
        # - risk penalty proportional to drawdown
        value_change = (cur_value - prev_value) / max(prev_value, 1e-9)

        overtrade_pen = 0.0
        if self.trades_today > self.cfg.max_trades_per_day:
            overtrade_pen = -self.cfg.overtrading_penalty * float(self.trades_today - self.cfg.max_trades_per_day)

        trend_bonus = 0.0
        price_delta = (cur_price - prev_price) / max(prev_price, 1e-9)
        if action == 0:  # Hold
            if self.shares > 0 and price_delta > 0:
                trend_bonus = self.cfg.hold_trend_reward
            if self.shares == 0 and price_delta < 0:
                trend_bonus = self.cfg.hold_trend_reward

        drawdown = (self.peak_value - cur_value) / max(self.peak_value, 1e-9)
        risk_pen = -self.cfg.risk_penalty_lambda * float(drawdown)

        reward = float(value_change + overtrade_pen + trend_bonus + risk_pen)

        info.update(
            {
                "portfolio_value": cur_value,
                "cash": self.cash,
                "shares": self.shares,
                "price": cur_price,
                "drawdown": float(drawdown),
                "trades_today": int(self.trades_today),
            }
        )

        return self._get_obs(), reward, terminated, truncated, info

    def render(self) -> None:
        if self.render_mode != "human":
            return
        p = self._price()
        v = self._portfolio_value(p)
        print(f"step={self.current_step} price={p:.2f} cash={self.cash:.2f} shares={self.shares} value={v:.2f}")

