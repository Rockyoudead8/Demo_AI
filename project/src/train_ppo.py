from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import A2C, DDPG, PPO
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv

from .data_loader import DataRequest, StockDataLoader
from .env import EnvConfig, StockTradingEnv
from .features import compute_indicators
from .sentiment import FinBertSentiment
from .utils import load_config, setup_logging


# SRS Ref: FR7 - Train RL Agents (PPO primary, plus DDPG and A2C per SRS)
# SRS Ref: FR12 - Model Persistence


class ContinuousActionWrapper(gym.Wrapper):
    """Wrap a Discrete(3) env as Box(1,) for DDPG compatibility.

    Action mapping:
    a in [-1, 1] -> Discrete:
      [-1,-1/3) => 2 (Sell)
      [-1/3,1/3) => 0 (Hold)
      [1/3,1] => 1 (Buy)
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        if a < -1.0 / 3.0:
            da = 2
        elif a < 1.0 / 3.0:
            da = 0
        else:
            da = 1
        return self.env.step(int(da))


def build_env(symbol: str, cfg_path: str) -> StockTradingEnv:
    cfg = load_config(cfg_path)
    logger = setup_logging(cfg["project"]["log_level"])

    loader = StockDataLoader(csv_cache_dir=cfg["data"]["csv_cache_dir"], log_level=cfg["project"]["log_level"])
    df = loader.load_one(DataRequest(symbol=symbol, period=cfg["data"]["default_period"], interval=cfg["data"]["default_interval"]))

    df = compute_indicators(
        df,
        rsi_window=cfg["features"]["rsi_window"],
        ema_windows=tuple(cfg["features"]["ema_windows"]),
        atr_window=cfg["features"]["atr_window"],
        bollinger_window=cfg["features"]["bollinger_window"],
        bollinger_std=cfg["features"]["bollinger_std"],
    )

    sent = FinBertSentiment(
        model_name=cfg["sentiment"]["model_name"],
        newsapi_env_var=cfg["news"]["newsapi_env_var"],
        cache_ttl_minutes=cfg["news"]["cache_ttl_minutes"],
        device=cfg["sentiment"]["device"],
        batch_size=cfg["sentiment"]["batch_size"],
        log_level=cfg["project"]["log_level"],
    )
    score = sent.get_sentiment_score(symbol)
    sentiments = np.full((len(df),), float(score), dtype=np.float32)

    env_cfg = EnvConfig(
        initial_cash=cfg["env"]["initial_cash"],
        max_position_fraction=cfg["env"]["max_position_fraction"],
        max_trades_per_day=cfg["env"]["max_trades_per_day"],
        overtrading_penalty=cfg["env"]["overtrading_penalty"],
        hold_trend_reward=cfg["env"]["hold_trend_reward"],
        risk_penalty_lambda=cfg["env"]["risk_penalty_lambda"],
    )

    logger.info("Built env for %s with sentiment=%.4f and %d rows", symbol, score, len(df))
    return StockTradingEnv(df=df, sentiment_scores=sentiments, cfg=env_cfg)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="project/config/config.yaml")
    p.add_argument("--symbol", default="RELIANCE.NS")
    p.add_argument("--timesteps", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    logger = setup_logging(cfg["project"]["log_level"])
    total_timesteps = int(args.timesteps or cfg["training"]["total_timesteps"])

    env = build_env(args.symbol, cfg_path=args.config)

    # PPO
    ppo_cfg = cfg["training"]["sb3"]["ppo"]
    logger.info("Training PPO for %d timesteps", total_timesteps)
    ppo_model = PPO(
        "MlpPolicy",
        DummyVecEnv([lambda: env]),
        verbose=1,
        learning_rate=ppo_cfg["learning_rate"],
        n_steps=ppo_cfg["n_steps"],
        batch_size=ppo_cfg["batch_size"],
    )
    ppo_model.learn(total_timesteps=total_timesteps)
    Path("project/models").mkdir(parents=True, exist_ok=True)
    ppo_model.save("project/models/ppo")

    # A2C
    a2c_cfg = cfg["training"]["sb3"]["a2c"]
    logger.info("Training A2C for %d timesteps", total_timesteps)
    a2c_model = A2C(
        "MlpPolicy",
        DummyVecEnv([lambda: env]),
        verbose=1,
        learning_rate=a2c_cfg["learning_rate"],
        n_steps=a2c_cfg["n_steps"],
    )
    a2c_model.learn(total_timesteps=total_timesteps)
    a2c_model.save("project/models/a2c")

    # DDPG (continuous wrapper)
    ddpg_cfg = cfg["training"]["sb3"]["ddpg"]
    logger.info("Training DDPG (wrapped) for %d timesteps", total_timesteps)
    ddpg_env = ContinuousActionWrapper(env)
    n_actions = ddpg_env.action_space.shape[-1]
    noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
    ddpg_model = DDPG(
        "MlpPolicy",
        DummyVecEnv([lambda: ddpg_env]),
        verbose=1,
        learning_rate=ddpg_cfg["learning_rate"],
        action_noise=noise,
    )
    ddpg_model.learn(total_timesteps=total_timesteps)
    ddpg_model.save("project/models/ddpg")

    logger.info("Saved PPO/A2C/DDPG models under project/models/")


if __name__ == "__main__":
    main()

