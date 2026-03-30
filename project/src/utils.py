import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


# SRS Ref: NFR6 - Maintainability (modular utilities)
# SRS Ref: NFR7 - Security (env vars for secrets)
# SRS Ref: NFR3 - Reliability (fallback + robust handling)


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(log_level: str = "INFO", log_dir: str | os.PathLike = "project/logs") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trading_system")
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(Path(log_dir) / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


@dataclass(frozen=True)
class CacheItem:
    value: Any
    expires_at_epoch: float


class TTLCache:
    """Small in-memory TTL cache for inference-time speed.

    SRS Ref: NFR1 - Performance (fast inference target)
    SRS Ref: NFR9 - Data Freshness (news sentiment refresh cadence)
    """

    def __init__(self) -> None:
        self._store: Dict[str, CacheItem] = {}

    def get(self, key: str) -> Optional[Any]:
        item = self._store.get(key)
        if not item:
            return None
        if time.time() >= item.expires_at_epoch:
            self._store.pop(key, None)
            return None
        return item.value

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        self._store[key] = CacheItem(value=value, expires_at_epoch=time.time() + ttl_seconds)


def env_get_required(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val

