from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from project.src.data_loader import DataRequest, StockDataLoader
from project.src.ensemble import EnsembleEngine, EnsembleWeights
from project.src.env import EnvConfig, StockTradingEnv
from project.src.features import compute_indicators
from project.src.sentiment import FinBertSentiment
from project.src.utils import load_config, setup_logging


# SRS Ref: FR11 - Streamlit Dashboard
# SRS Ref: FR13 - Multi-Stock Support
# SRS Ref: NFR4 - Usability (minimal configuration)


def candlestick_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price",
            )
        ]
    )
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10))
    return fig


def main() -> None:
    cfg_path = st.sidebar.text_input("Config path", value="project/config/config.yaml")
    cfg = load_config(cfg_path)
    logger = setup_logging(cfg["project"]["log_level"])

    st.title("Intelligent Stock Trading Dashboard")

    symbols = cfg["data"]["default_symbols"]
    symbol = st.sidebar.selectbox("Stock Symbol", symbols, index=0)
    period = st.sidebar.selectbox("Period", ["1mo", "3mo", "6mo", "1y", "2y"], index=4)
    interval = st.sidebar.selectbox("Interval", ["1d", "1h"], index=0)

    run_btn = st.sidebar.button("Run Analysis")
    st.sidebar.caption("Set `NEWSAPI_KEY` env var for sentiment.")

    if not run_btn:
        st.info("Choose a symbol and click **Run Analysis**.")
        return

    loader = StockDataLoader(csv_cache_dir=cfg["data"]["csv_cache_dir"], log_level=cfg["project"]["log_level"])
    df = loader.load_one(DataRequest(symbol=symbol, period=period, interval=interval))
    df_feat = compute_indicators(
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
    sentiment_score = sent.get_sentiment_score(symbol)

    # Build one-step observation using last row
    last = df_feat.iloc[-1]
    obs = np.array(
        [
            float(last["Close"]),
            float(last["rsi"]),
            float(last["macd"]),
            float(last["ema_12"]),
            float(last["ema_26"]),
            float(last["bb_high"]),
            float(last["bb_low"]),
            float(last["atr"]),
            float(sentiment_score),
        ],
        dtype=np.float32,
    )

    models_dir = Path("project/models")
    if not models_dir.exists():
        st.error("Models directory not found. Train models first (see README).")
        return

    weights = EnsembleWeights(**cfg["ensemble"]["weights"])
    try:
        engine = EnsembleEngine.load_from_dir(models_dir, weights=weights)
    except Exception as e:
        st.error(f"Failed to load models from `{models_dir}`. Train models first. Error: {e}")
        return

    final_action, vote_scores, model_actions = engine.ensemble_action(obs)
    action_names = ["HOLD", "BUY", "SELL"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price", f"{float(last['Close']):.2f}")
    c2.metric("Sentiment Score", f"{sentiment_score:.3f}")
    c3.metric("Ensemble Action", action_names[final_action])
    c4.metric("Models Loaded", str(len(model_actions)))

    st.subheader("Model Predictions")
    st.json({k: action_names[int(v)] for k, v in model_actions.items()})

    st.subheader("Ensemble Vote Scores")
    st.json({action_names[k]: float(v) for k, v in vote_scores.items()})

    st.subheader("Price Chart (Candlesticks)")
    st.plotly_chart(candlestick_chart(df.tail(150)), use_container_width=True)

    st.subheader("Indicators (latest)")
    st.dataframe(
        pd.DataFrame(
            {
                "rsi": [float(last["rsi"])],
                "macd": [float(last["macd"])],
                "ema_12": [float(last["ema_12"])],
                "ema_26": [float(last["ema_26"])],
                "bb_high": [float(last["bb_high"])],
                "bb_low": [float(last["bb_low"])],
                "atr": [float(last["atr"])],
            }
        )
    )


if __name__ == "__main__":
    main()

