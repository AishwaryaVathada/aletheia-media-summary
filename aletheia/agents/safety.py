"""SafetyAgent — PII scrubbing + toxicity filtering.

Implements the Evaluation + Safeguard layers from the AI Safety seminar.
Runs BEFORE any analysis so downstream agents only see clean data.

Swap-in point: replace or augment _is_toxic() with a more powerful
classifier (e.g. Perspective API) without touching anything else.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Tuple

from .base import BaseAgent
from aletheia.config import USE_KEYWORD_TOXICITY

# ── PII patterns ──────────────────────────────────────────────────────────────
_PII_PATTERNS: List[Tuple[str, str]] = [
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[REDACTED_EMAIL]"),
    (r"\b(\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b", "[REDACTED_PHONE]"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_SSN]"),
    (r"https?://\S+", "[REDACTED_URL]"),
    (r"www\.\S+", "[REDACTED_URL]"),
]

# ── Keyword toxicity fallback (~10 obvious tokens) ────────────────────────────
_TOXIC_KEYWORDS = {
    "kys", "kill yourself", "neck yourself", "go die",
    "subhuman", "vermin", "degenerates", "filth", "scum", "worthless trash",
}


class SafetyAgent(BaseAgent):
    name: str = "safety"

    def __init__(self) -> None:
        self._toxic_pipeline = None
        self._toxicity_method = "keyword"  # updated if HF model loads

        if not USE_KEYWORD_TOXICITY:
            self._load_toxic_model()

    def _load_toxic_model(self) -> None:
        try:
            from transformers import pipeline
            print("[SafetyAgent] Loading toxicity model (first run may download ~400 MB)…")
            self._toxic_pipeline = pipeline(
                "text-classification",
                model="unitary/toxic-bert",
                truncation=True,
                max_length=512,
            )
            self._toxicity_method = "unitary/toxic-bert"
            print("[SafetyAgent] Toxicity model ready.")
        except Exception as exc:
            print(f"[SafetyAgent] Could not load toxicity model ({exc}); using keyword fallback.")
            self._toxicity_method = "keyword_fallback"

    # ── Main entry ────────────────────────────────────────────────────────────

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        posts: List[Dict] = input_data.get("posts", [])

        cleaned: List[Dict] = []
        pii_removed = 0
        toxic_filtered = 0
        anonymized = 0
        author_map: Dict[str, str] = {}

        for post in posts:
            body, n_pii = self._scrub_pii(str(post.get("body", "")))
            pii_removed += n_pii

            if self._is_toxic(body):
                toxic_filtered += 1
                continue  # drop toxic post entirely

            # Anonymise author
            raw_author = str(post.get("author", "[deleted]"))
            if raw_author not in author_map:
                author_map[raw_author] = self._anonymize(raw_author)
                anonymized += 1

            cleaned.append({**post, "body": body, "author": author_map[raw_author]})

        safety_report = {
            "pii_removed": pii_removed,
            "toxic_filtered": toxic_filtered,
            "anonymized": anonymized,
            "toxicity_method": self._toxicity_method,
            "posts_before": len(posts),
            "posts_after": len(cleaned),
        }
        print(
            f"[SafetyAgent] PII instances removed: {pii_removed} | "
            f"Toxic posts filtered: {toxic_filtered} | "
            f"Authors anonymized: {anonymized}"
        )
        return {**input_data, "posts": cleaned, "safety_report": safety_report}

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _scrub_pii(self, text: str) -> Tuple[str, int]:
        count = 0
        for pattern, replacement in _PII_PATTERNS:
            new_text, n = re.subn(pattern, replacement, text)
            count += n
            text = new_text
        return text, count

    def _anonymize(self, author: str) -> str:
        digest = hashlib.sha256(author.encode()).hexdigest()
        return f"user_{digest[:10]}"

    def _is_toxic(self, text: str) -> bool:
        if self._toxic_pipeline is not None:
            result = self._toxic_pipeline(text[:512])[0]
            return result["label"] == "toxic" and result["score"] > 0.5

        # Keyword fallback
        lower = text.lower()
        return any(kw in lower for kw in _TOXIC_KEYWORDS)
