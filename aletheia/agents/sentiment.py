"""SentimentAgent — classifies each post with DistilBERT SST-2.

The model is cached as a class attribute so it loads only once per process,
even if the agent is instantiated multiple times.

Swap-in point: to add emotion detection or stance analysis, subclass this
agent (or create a parallel one) and add it to the orchestrator pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import BaseAgent
from aletheia.config import SENTIMENT_MODEL


class SentimentAgent(BaseAgent):
    name: str = "sentiment"

    # Class-level cache: survives across instantiations within the same process
    _pipeline: Optional[Any] = None

    def __init__(self) -> None:
        if SentimentAgent._pipeline is None:
            self._load_model()

    @classmethod
    def _load_model(cls) -> None:
        from transformers import pipeline as hf_pipeline
        print(
            f"[SentimentAgent] First run — downloading model (~250 MB). "
            "Subsequent runs are fast."
        )
        cls._pipeline = hf_pipeline(
            "text-classification",
            model=SENTIMENT_MODEL,
            truncation=True,
            max_length=512,
        )
        print("[SentimentAgent] Model ready.")

    # ── Main entry ────────────────────────────────────────────────────────────

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        posts: List[Dict] = input_data.get("posts", [])

        if not posts:
            return input_data

        texts = [str(p.get("body", ""))[:512] or " " for p in posts]

        results = self._run_batched(texts, batch_size=16)

        enriched = []
        for post, res in zip(posts, results):
            enriched.append({
                **post,
                "sentiment": res["label"],      # "POSITIVE" or "NEGATIVE"
                "confidence": round(res["score"], 4),
            })

        pos = sum(1 for p in enriched if p["sentiment"] == "POSITIVE")
        neg = len(enriched) - pos
        print(f"[SentimentAgent] Analysed {len(enriched)} posts — {pos} positive, {neg} negative")
        return {**input_data, "posts": enriched}

    # ── Batching ──────────────────────────────────────────────────────────────

    def _run_batched(self, texts: List[str], batch_size: int) -> List[Dict]:
        all_results: List[Dict] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_results = SentimentAgent._pipeline(batch)  # type: ignore[misc]
            # pipeline returns a list of dicts when given a list
            if isinstance(batch_results, dict):
                batch_results = [batch_results]
            all_results.extend(batch_results)
        return all_results
