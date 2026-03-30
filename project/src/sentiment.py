from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

from newsapi import NewsApiClient
from transformers import pipeline

from .utils import TTLCache, env_get_required, setup_logging


# SRS Ref: FR3 - Fetch News Headlines
# SRS Ref: FR4 - Perform Sentiment Analysis (FinBERT) -> normalized [-1, +1]
# SRS Ref: NFR1 - Performance (fast inference)
# SRS Ref: NFR7 - Security (API keys in env vars)
# SRS Ref: NFR9 - Data Freshness (refresh at least every 60 minutes)


_CLEAN_RE_URL = re.compile(r"http\S+")
_CLEAN_RE_CHARS = re.compile(r"[^A-Za-z0-9 \.\,\-\%\+\:\;\(\)\[\]\'\"]+")


def clean_text(text: str) -> str:
    text = _CLEAN_RE_URL.sub("", text)
    text = _CLEAN_RE_CHARS.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@dataclass(frozen=True)
class NewsQuery:
    query: str
    language: str = "en"
    sort_by: str = "publishedAt"
    page_size: int = 20


class FinBertSentiment:
    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        newsapi_env_var: str = "NEWSAPI_KEY",
        cache_ttl_minutes: int = 60,
        device: str = "auto",
        batch_size: int = 16,
        log_level: str = "INFO",
    ) -> None:
        self.logger = setup_logging(log_level=log_level)
        self.cache = TTLCache()
        self.cache_ttl_seconds = int(cache_ttl_minutes * 60)

        api_key = env_get_required(newsapi_env_var)
        self.news_client = NewsApiClient(api_key=api_key)

        hf_device = -1
        if device == "cuda":
            hf_device = 0
        elif device == "cpu":
            hf_device = -1

        # SRS Ref: Section 3.3 - Sentiment Analysis Module
        self.pipe = pipeline(
            "sentiment-analysis",
            model=model_name,
            tokenizer=model_name,
            device=hf_device,
        )
        self.batch_size = batch_size

    def fetch_headlines(self, q: NewsQuery) -> List[str]:
        cache_key = f"headlines::{q.query}::{q.language}::{q.sort_by}::{q.page_size}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        res = self.news_client.get_everything(
            q=q.query,
            language=q.language,
            sort_by=q.sort_by,
            page_size=q.page_size,
        )
        articles = res.get("articles", []) if isinstance(res, dict) else []
        headlines = []
        for a in articles:
            title = (a or {}).get("title") or ""
            if title.strip():
                headlines.append(title.strip())

        self.cache.set(cache_key, headlines, ttl_seconds=self.cache_ttl_seconds)
        return headlines

    def _label_to_signed(self, label: str, confidence: float) -> float:
        lab = (label or "").lower()
        if "pos" in lab:
            return +1.0 * confidence
        if "neg" in lab:
            return -1.0 * confidence
        return 0.0

    def score_headlines(self, headlines: List[str]) -> float:
        if not headlines:
            return 0.0
        cleaned = [clean_text(h) for h in headlines if h and h.strip()]
        if not cleaned:
            return 0.0

        results = []
        for i in range(0, len(cleaned), self.batch_size):
            batch = cleaned[i : i + self.batch_size]
            results.extend(self.pipe(batch))

        signed_sum = 0.0
        n = 0
        for r in results:
            label = r.get("label", "")
            conf = float(r.get("score", 0.0))
            signed_sum += self._label_to_signed(label, conf)
            n += 1

        if n == 0:
            return 0.0

        # Normalized to [-1, +1] by averaging signed confidence.
        score = signed_sum / n
        if score > 1.0:
            return 1.0
        if score < -1.0:
            return -1.0
        return float(score)

    def get_sentiment_score(self, symbol: str, extra_keywords: Optional[List[str]] = None) -> float:
        # Cache at sentiment-score level (fast inference)
        key = f"sentiment::{symbol}::{','.join(extra_keywords or [])}"
        cached = self.cache.get(key)
        if cached is not None:
            return float(cached)

        query_terms = [symbol]
        if extra_keywords:
            query_terms.extend(extra_keywords)
        q = " OR ".join(query_terms)

        try:
            headlines = self.fetch_headlines(NewsQuery(query=q))
            score = self.score_headlines(headlines)
        except Exception as e:
            self.logger.warning("Sentiment fetch/score failed (%s). Returning neutral.", e)
            score = 0.0

        self.cache.set(key, score, ttl_seconds=self.cache_ttl_seconds)
        self.logger.info(
            "Sentiment score for %s at %s: %.4f",
            symbol,
            datetime.now(timezone.utc).isoformat(),
            score,
        )
        return float(score)

