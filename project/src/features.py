from __future__ import annotations

import pandas as pd
import ta


# SRS Ref: FR2 - Compute Technical Indicators
# SRS Ref: Section 3.2 - Feature Engineering Module


def compute_indicators(
    df: pd.DataFrame,
    rsi_window: int = 14,
    ema_windows: tuple[int, int] = (12, 26),
    atr_window: int = 14,
    bollinger_window: int = 20,
    bollinger_std: float = 2.0,
) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]

    df["rsi"] = ta.momentum.RSIIndicator(close, window=rsi_window).rsi()
    macd = ta.trend.MACD(close)
    df["macd"] = macd.macd()

    ema_12, ema_26 = ema_windows
    df["ema_12"] = ta.trend.EMAIndicator(close, window=ema_12).ema_indicator()
    df["ema_26"] = ta.trend.EMAIndicator(close, window=ema_26).ema_indicator()

    bb = ta.volatility.BollingerBands(close, window=bollinger_window, window_dev=bollinger_std)
    df["bb_high"] = bb.bollinger_hband()
    df["bb_low"] = bb.bollinger_lband()

    df["atr"] = ta.volatility.AverageTrueRange(df["High"], df["Low"], close, window=atr_window).average_true_range()

    df.dropna(inplace=True)
    return df

