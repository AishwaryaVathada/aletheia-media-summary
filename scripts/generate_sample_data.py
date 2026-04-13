"""Generate synthetic Reddit-style data for offline development/demos.

Creates data/raw/reddit_sample.csv with 500 rows:
  - ~200 positive posts (supportive/enthusiastic tone)
  - ~200 negative posts (critical/frustrated tone)
  - ~100 neutral/mixed posts
  - Realistic reply tree via parent_id (threads of 5–10 posts)
"""

from __future__ import annotations

import random
import time
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
OUT_PATH = ROOT / "data" / "raw" / "reddit_sample.csv"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

random.seed(42)

# ── Content pools ─────────────────────────────────────────────────────────────

POSITIVE_BODIES = [
    "This is genuinely great news. Really glad to see progress here.",
    "I've been following this for months and the results are impressive.",
    "Honestly surprised — this is much better than I expected.",
    "People are finally taking this seriously and it shows.",
    "Strong work by everyone involved. This is exactly what was needed.",
    "The evidence is clear and the community response has been wonderful.",
    "Finally some good news in this space. Really encouraging development.",
    "This research confirms what many of us suspected. Positive step forward.",
    "Incredible to see such effective collaboration on a complex issue.",
    "Kudos to the team — this is a meaningful, well-executed initiative.",
    "The data speaks for itself. Optimistic about where this is heading.",
    "I showed this to my colleagues and everyone was impressed.",
    "Long overdue but better late than never. Really positive outcome.",
    "This is the kind of transparency and accountability we need more of.",
    "Brilliant work. Sets a high standard for future efforts.",
]

NEGATIVE_BODIES = [
    "This is deeply frustrating. Nothing has changed despite years of promises.",
    "The data shows the opposite of what they claim. Completely misleading.",
    "How many times do we have to go through this before something actually changes?",
    "Classic case of talking big and delivering nothing.",
    "The methodology here is flawed and the conclusions don't hold up.",
    "Tired of hearing excuses. The numbers are worse than last year.",
    "This entire initiative has been a waste of time and resources.",
    "They keep moving the goalposts instead of addressing root causes.",
    "Disappointing but not surprising. This pattern keeps repeating itself.",
    "The media coverage ignores the serious problems with this approach.",
    "Why does nobody in charge ever face any consequences for these failures?",
    "The community deserves better than this half-baked response.",
    "Read the fine print — this is far less significant than reported.",
    "Another glossy report with no real plan of action behind it.",
    "Broken promises again. I've stopped expecting anything different.",
]

NEUTRAL_BODIES = [
    "Interesting findings. I'll need to read the full report before forming an opinion.",
    "Has anyone looked at the methodology section? Curious about the sample size.",
    "This is worth discussing. There are valid points on both sides.",
    "Sharing for discussion — what do others think about the second chart?",
    "Context matters here. The headline doesn't quite capture the nuance.",
    "Follow-up question: how does this compare with last year's data?",
    "Moderately useful study but the sample is limited to one region.",
    "Anyone have a link to the original source? I'd like to verify myself.",
    "The issue is more complex than either camp wants to admit.",
    "Worth noting that this study was funded by a party with a stake in the outcome.",
]

SUBREDDITS = ["politics", "technology", "science", "worldnews", "news"]
AUTHORS = [f"user_{uuid.uuid4().hex[:8]}" for _ in range(80)]

BASE_TIME = int(time.time()) - 7 * 24 * 3600  # one week ago


# ── Generation ────────────────────────────────────────────────────────────────

def make_post(post_id: str, parent_id: str, body: str, score_range=(1, 500)) -> dict:
    return {
        "id": post_id,
        "author": random.choice(AUTHORS),
        "body": body,
        "parent_id": parent_id,
        "score": random.randint(*score_range),
        "subreddit": random.choice(SUBREDDITS),
        "created_utc": BASE_TIME + random.randint(0, 7 * 24 * 3600),
    }


rows = []
post_ids = []  # accumulate ids for parent linkage

# ── Positive cluster ──────────────────────────────────────────────────────────
for _ in range(25):  # 25 threads × ~10 posts each
    root_id = uuid.uuid4().hex[:8]
    root_body = random.choice(POSITIVE_BODIES)
    rows.append(make_post(root_id, "", root_body, (50, 2000)))
    post_ids.append(root_id)
    parent = root_id
    for _ in range(random.randint(4, 9)):
        cid = uuid.uuid4().hex[:8]
        rows.append(make_post(cid, f"t1_{parent}", random.choice(POSITIVE_BODIES), (1, 200)))
        post_ids.append(cid)
        parent = cid if random.random() > 0.4 else root_id

# ── Negative cluster ──────────────────────────────────────────────────────────
for _ in range(25):
    root_id = uuid.uuid4().hex[:8]
    root_body = random.choice(NEGATIVE_BODIES)
    rows.append(make_post(root_id, "", root_body, (10, 1500)))
    post_ids.append(root_id)
    parent = root_id
    for _ in range(random.randint(4, 9)):
        cid = uuid.uuid4().hex[:8]
        rows.append(make_post(cid, f"t1_{parent}", random.choice(NEGATIVE_BODIES), (1, 150)))
        post_ids.append(cid)
        parent = cid if random.random() > 0.4 else root_id

# ── Neutral / mixed ───────────────────────────────────────────────────────────
for _ in range(20):
    root_id = uuid.uuid4().hex[:8]
    rows.append(make_post(root_id, "", random.choice(NEUTRAL_BODIES), (5, 300)))
    post_ids.append(root_id)
    for _ in range(random.randint(3, 8)):
        cid = uuid.uuid4().hex[:8]
        body = random.choice(NEUTRAL_BODIES + POSITIVE_BODIES + NEGATIVE_BODIES)
        rows.append(make_post(cid, f"t1_{root_id}", body, (1, 80)))
        post_ids.append(cid)

# ── Truncate / shuffle to exactly 500 ────────────────────────────────────────
random.shuffle(rows)
rows = rows[:500]

df = pd.DataFrame(rows)
df.to_csv(OUT_PATH, index=False)
print(f"[generate_sample_data] Wrote {len(df)} rows → {OUT_PATH}")
print(f"  Subreddits: {df['subreddit'].value_counts().to_dict()}")
