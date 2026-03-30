from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

from .data_loader import DataRequest, StockDataLoader
from .ddqn import DDQNConfig, train_ddqn
from .env import EnvConfig, StockTradingEnv
from .features import compute_indicators
from .sentiment import FinBertSentiment
from .utils import load_config, setup_logging


# SRS Ref: FR1 - Load Stock Data
# SRS Ref: FR2 - Compute Technical Indicators
# SRS Ref: FR3/FR4 - News + FinBERT Sentiment
# SRS Ref: FR6 - RL Environment
# SRS Ref: FR7 - Train RL Agents
# SRS Ref: FR12 - Model Persistence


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

    # SRS Ref: FR5 - Build State Vector (sentiment injected)
    # Practical note: SRS shows per-step sentiment_scores; for offline training we broadcast
    # the latest aggregated sentiment across the episode to keep inference fast and robust.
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


def train_sb3_dqn(env: StockTradingEnv, total_timesteps: int, out_path: Path, cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    dqn_cfg = cfg["training"]["sb3"]["dqn"]

    vec_env = DummyVecEnv([lambda: env])
    model = DQN(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=dqn_cfg["learning_rate"],
        buffer_size=dqn_cfg["buffer_size"],
        learning_starts=dqn_cfg["learning_starts"],
        batch_size=dqn_cfg["batch_size"],
        train_freq=dqn_cfg["train_freq"],
        target_update_interval=dqn_cfg["target_update_interval"],
        exploration_fraction=dqn_cfg["exploration_fraction"],
        exploration_final_eps=dqn_cfg["exploration_final_eps"],
    )
    model.learn(total_timesteps=int(total_timesteps))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))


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

    # Train SB3 DQN
    logger.info("Training SB3 DQN for %d timesteps", total_timesteps)
    train_sb3_dqn(env, total_timesteps, out_path=Path("project/models/dqn_sb3"), cfg_path=args.config)
    logger.info("Saved SB3 DQN to project/models/dqn_sb3.zip")

    # Train Custom Double DQN
    logger.info("Training custom Double DQN for %d timesteps", total_timesteps)
    ddqn_cfg = DDQNConfig()
    agent, metrics = train_ddqn(env, total_timesteps=total_timesteps, cfg=ddqn_cfg, device="cpu", deterministic_eval=True)
    agent.save("project/models/ddqn_custom")
    logger.info("Saved DDQN to project/models/ddqn_custom.(pt/json); metrics=%s", metrics)


if __name__ == "__main__":
    main()

