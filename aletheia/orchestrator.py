"""TrendLensOrchestrator — wires agents into a linear pipeline.

To add a new stage:
    1. Import your new agent.
    2. Instantiate it in __init__.
    3. Call its .run(data) in the right position inside run().
    4. Call self.provenance.record_step() with a summary dict.

The pipeline is intentionally linear and explicit — no magic, no framework.
"""

from __future__ import annotations

from typing import Any, Dict

from aletheia.agents.fetcher import RedditFetcher
from aletheia.agents.safety import SafetyAgent
from aletheia.agents.sentiment import SentimentAgent
from aletheia.agents.graph import GraphAgent
from aletheia.provenance import ProvenanceLog


class TrendLensOrchestrator:
    def __init__(self) -> None:
        # Agents are stateless after __init__; safe to reuse across runs.
        print("[Orchestrator] Initialising agents…")
        self.fetcher = RedditFetcher()
        self.safety = SafetyAgent()
        self.sentiment = SentimentAgent()
        self.graph = GraphAgent()
        print("[Orchestrator] Ready.\n")

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def run(
        self,
        subreddit: str = "politics",
        query: str = "",
        limit: int = 100,
    ) -> Dict[str, Any]:
        self.provenance = ProvenanceLog()
        config = {"subreddit": subreddit, "query": query, "limit": limit}
        self.provenance.set_config(config)

        print(f"\n{'='*60}")
        print(f"[Orchestrator] Run {self.provenance.run_id}")
        print(f"[Orchestrator] Config: {config}")
        print(f"{'='*60}")

        # 1. Fetch ─────────────────────────────────────────────────────────────
        data = self.fetcher.run({"subreddit": subreddit, "query": query, "limit": limit})
        self.provenance.record_step("fetch", {"posts_fetched": len(data.get("posts", []))})

        # 2. Safety (must run BEFORE any analysis) ────────────────────────────
        data = self.safety.run(data)
        self.provenance.record_step("safety", data.get("safety_report", {}))

        # 3. Sentiment ─────────────────────────────────────────────────────────
        data = self.sentiment.run(data)
        posts = data.get("posts", [])
        pos = sum(1 for p in posts if p.get("sentiment") == "POSITIVE")
        self.provenance.record_step(
            "sentiment",
            {"total": len(posts), "positive": pos, "negative": len(posts) - pos},
        )

        # 4. Graph ─────────────────────────────────────────────────────────────
        data = self.graph.run(data)
        self.provenance.record_step("graph", data.get("stats", {}))

        # ── Persist provenance ────────────────────────────────────────────────
        prov_path = self.provenance.save()
        data["provenance_path"] = prov_path
        data["provenance"] = self.provenance.to_dict()

        print(f"[Orchestrator] Pipeline complete. Posts ready: {len(posts)}\n")
        return data
