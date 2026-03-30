from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from .utils import setup_logging


# SRS Ref: FR1 - Load Stock Data
# SRS Ref: NFR3 - Reliability (API failures -> CSV fallback)
# SRS Ref: NFR7 - Security (no hard-coded API keys; yfinance uses public endpoints)


@dataclass(frozen=True)
class DataRequest:
    symbol: str
    period: str = "2y"
    interval: str = "1d"


class StockDataLoader:
    def __init__(self, csv_cache_dir: str | os.PathLike = "project/data", log_level: str = "INFO") -> None:
        self.csv_cache_dir = Path(csv_cache_dir)
        self.csv_cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logging(log_level=log_level)

    def _cache_path(self, req: DataRequest) -> Path:
        safe = req.symbol.replace("^", "IDX_").replace("/", "_")
        return self.csv_cache_dir / f"{safe}__{req.period}__{req.interval}.csv"

    def _normalize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.copy()
        df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)

        rename = {c: c.title() for c in df.columns}
        df.rename(columns=rename, inplace=True)

        expected = ["Open", "High", "Low", "Close", "Volume"]
        missing = [c for c in expected if c not in df.columns]
        if missing:
            self.logger.warning("Missing expected columns %s", missing)

        df.dropna(subset=["Close"], inplace=True)
        return df

    def load_one(self, req: DataRequest, allow_csv_fallback: bool = True) -> pd.DataFrame:
        cache_path = self._cache_path(req)
        try:
            self.logger.info("Fetching %s via yfinance (period=%s interval=%s)", req.symbol, req.period, req.interval)
            df = yf.download(req.symbol, period=req.period, interval=req.interval, progress=False, auto_adjust=False)
            df = self._normalize_df(df)
            if df.empty:
                raise RuntimeError("Empty data returned from API")
            df.to_csv(cache_path)
            return df
        except Exception as e:
            self.logger.warning("API fetch failed for %s (%s)", req.symbol, e)
            if not allow_csv_fallback:
                raise
            if cache_path.exists():
                self.logger.info("Falling back to CSV cache %s", cache_path)
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                return self._normalize_df(df)
            raise RuntimeError(f"No CSV fallback available for {req.symbol} at {cache_path}") from e

    def load_many(self, requests: List[DataRequest], allow_csv_fallback: bool = True) -> Dict[str, pd.DataFrame]:
        # SRS Ref: FR13 - Multi-Stock Support
        out: Dict[str, pd.DataFrame] = {}
        for req in requests:
            out[req.symbol] = self.load_one(req, allow_csv_fallback=allow_csv_fallback)
        return out

