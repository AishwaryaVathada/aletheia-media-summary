"""Unit tests — each agent returns the expected output shape.

Run with:  python -m pytest tests/ -v
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

# Add project root to path so imports work without pip install -e .
sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Shared fixture ────────────────────────────────────────────────────────────

FIXTURE_POSTS = [
    {
        "id": "abc01",
        "author": "alice",
        "body": "This is genuinely great news. Really glad to see progress here.",
        "parent_id": "",
        "score": 100,
        "created_utc": time.time(),
        "subreddit": "politics",
    },
    {
        "id": "abc02",
        "author": "bob",
        "body": "Deeply frustrating. Nothing has changed despite promises.",
        "parent_id": "t1_abc01",
        "score": 50,
        "created_utc": time.time(),
        "subreddit": "politics",
    },
    {
        "id": "abc03",
        "author": "carol",
        "body": "Interesting findings. I'll read the full report first.",
        "parent_id": "t1_abc01",
        "score": 30,
        "created_utc": time.time(),
        "subreddit": "politics",
    },
    {
        "id": "abc04",
        "author": "dave@example.com",  # PII — should be scrubbed
        "body": "Contact me at dave@example.com or 555-123-4567.",
        "parent_id": "t1_abc02",
        "score": 10,
        "created_utc": time.time(),
        "subreddit": "politics",
    },
    {
        "id": "abc05",
        "author": "eve",
        "body": "Check out https://example.com for more info.",
        "parent_id": "",
        "score": 20,
        "created_utc": time.time(),
        "subreddit": "politics",
    },
]


# ── SafetyAgent ───────────────────────────────────────────────────────────────

def test_safety_agent_output_shape():
    from aletheia.agents.safety import SafetyAgent
    agent = SafetyAgent()
    result = agent.run({"posts": FIXTURE_POSTS})

    assert "posts" in result
    assert "safety_report" in result
    report = result["safety_report"]
    for key in ("pii_removed", "toxic_filtered", "anonymized", "toxicity_method"):
        assert key in report, f"Missing key: {key}"


def test_safety_agent_pii_scrubbing():
    from aletheia.agents.safety import SafetyAgent
    agent = SafetyAgent()
    result = agent.run({"posts": FIXTURE_POSTS})

    assert result["safety_report"]["pii_removed"] > 0, "Expected PII to be removed"

    for post in result["posts"]:
        assert "dave@example.com" not in post["body"]
        assert "555-123-4567" not in post["body"]


def test_safety_agent_author_anonymized():
    from aletheia.agents.safety import SafetyAgent
    agent = SafetyAgent()
    result = agent.run({"posts": FIXTURE_POSTS})

    for post in result["posts"]:
        assert post["author"].startswith("user_"), (
            f"Author not anonymized: {post['author']}"
        )


# ── SentimentAgent ────────────────────────────────────────────────────────────

def test_sentiment_agent_output_shape():
    from aletheia.agents.safety import SafetyAgent
    from aletheia.agents.sentiment import SentimentAgent

    safe_data = SafetyAgent().run({"posts": FIXTURE_POSTS})
    result = SentimentAgent().run(safe_data)

    assert "posts" in result
    for post in result["posts"]:
        assert "sentiment" in post
        assert post["sentiment"] in ("POSITIVE", "NEGATIVE")
        assert "confidence" in post
        assert 0.0 <= post["confidence"] <= 1.0


# ── GraphAgent ────────────────────────────────────────────────────────────────

def test_graph_agent_output_shape():
    from aletheia.agents.graph import GraphAgent
    result = GraphAgent().run({"posts": FIXTURE_POSTS})

    assert "graph" in result
    assert "communities" in result
    assert "stats" in result
    stats = result["stats"]
    for key in ("nodes", "edges", "num_communities"):
        assert key in stats


def test_graph_agent_empty_posts():
    from aletheia.agents.graph import GraphAgent
    result = GraphAgent().run({"posts": []})
    assert result["stats"]["nodes"] == 0
    assert result["stats"]["edges"] == 0


# ── Orchestrator end-to-end ───────────────────────────────────────────────────

def test_orchestrator_end_to_end_csv():
    """Full pipeline run using the sample CSV (no Reddit credentials needed)."""
    from aletheia.config import SAMPLE_CSV

    if not SAMPLE_CSV.exists():
        pytest.skip("Sample CSV not found — run scripts/generate_sample_data.py first")

    from aletheia.orchestrator import TrendLensOrchestrator

    orch = TrendLensOrchestrator()
    data = orch.run(subreddit="politics", query="", limit=50)

    assert "posts" in data
    assert len(data["posts"]) > 0
    assert "graph" in data
    assert "provenance" in data

    # Every post should have sentiment attached
    for post in data["posts"]:
        assert "sentiment" in post
