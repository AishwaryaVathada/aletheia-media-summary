"""RedditFetcher — pulls posts via PRAW or falls back to a local CSV.

Swap-in point: to add a new data source (Twitter, HackerNews, …) create a
sibling file (e.g. agents/hn_fetcher.py), subclass BaseAgent with the same
output schema, and plug it into the orchestrator.
"""

from __future__ import annotations

import pandas as pd
from typing import Any, Dict, List

from .base import BaseAgent
from aletheia.config import (
    REDDIT_CLIENT_ID,
    REDDIT_CLIENT_SECRET,
    REDDIT_USER_AGENT,
    SAMPLE_CSV,
)


class RedditFetcher(BaseAgent):
    name: str = "fetcher"

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        subreddit: str = input_data.get("subreddit", "politics")
        query: str = input_data.get("query", "")
        limit: int = int(input_data.get("limit", 100))

        if REDDIT_CLIENT_ID:
            print("[RedditFetcher] Mode: LIVE (PRAW)")
            posts = self._fetch_praw(subreddit, query, limit)
        else:
            print("[RedditFetcher] Mode: CSV FALLBACK (no Reddit credentials found)")
            posts = self._fetch_csv(subreddit, query, limit)

        print(f"[RedditFetcher] Retrieved {len(posts)} posts")
        return {"posts": posts}

    # ── PRAW ──────────────────────────────────────────────────────────────────

    def _fetch_praw(self, subreddit: str, query: str, limit: int) -> List[Dict]:
        import praw  # only imported when credentials present

        reddit = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT,
            read_only=True,
        )
        sub = reddit.subreddit(subreddit)
        listing = sub.search(query, limit=limit) if query else sub.hot(limit=limit)

        posts = []
        for submission in listing:
            posts.append({
                "id": submission.id,
                "author": str(submission.author) if submission.author else "[deleted]",
                "body": submission.selftext or submission.title,
                "parent_id": "",
                "score": submission.score,
                "created_utc": float(submission.created_utc),
                "subreddit": subreddit,
            })
            # Also pull top-level comments (up to limit)
            submission.comments.replace_more(limit=0)
            for comment in list(submission.comments)[:20]:
                posts.append({
                    "id": comment.id,
                    "author": str(comment.author) if comment.author else "[deleted]",
                    "body": comment.body,
                    "parent_id": comment.parent_id,
                    "score": comment.score,
                    "created_utc": float(comment.created_utc),
                    "subreddit": subreddit,
                })
        return posts[:limit]

    # ── CSV fallback ──────────────────────────────────────────────────────────

    def _fetch_csv(self, subreddit: str, query: str, limit: int) -> List[Dict]:
        if not SAMPLE_CSV.exists():
            raise FileNotFoundError(
                f"Sample CSV not found at {SAMPLE_CSV}. "
                "Run: python scripts/generate_sample_data.py"
            )

        df = pd.read_csv(SAMPLE_CSV)

        # Filter by subreddit if column present and not the catch-all default
        if "subreddit" in df.columns and subreddit != "politics":
            mask = df["subreddit"].str.lower() == subreddit.lower()
            if mask.any():
                df = df[mask]

        # Simple text filter
        if query:
            mask = df["body"].str.contains(query, case=False, na=False)
            df = df[mask]

        df = df.head(limit)

        required = ["id", "author", "body", "parent_id", "score", "created_utc", "subreddit"]
        for col in required:
            if col not in df.columns:
                df[col] = "" if col in ("author", "body", "parent_id", "subreddit") else 0

        return df[required].to_dict(orient="records")
