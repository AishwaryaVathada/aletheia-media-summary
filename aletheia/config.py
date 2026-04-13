"""Central configuration — reads .env and exposes typed constants."""

from pathlib import Path
from dotenv import load_dotenv
import os

# Load .env from project root (one level above this package)
_ROOT = Path(__file__).parent.parent
load_dotenv(_ROOT / ".env")

# ── Reddit API credentials (optional) ────────────────────────────────────────
REDDIT_CLIENT_ID: str = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET: str = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT: str = os.getenv("REDDIT_USER_AGENT", "aletheia/0.1")

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR: Path = _ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
OUTPUT_DIR: Path = DATA_DIR / "outputs"
SAMPLE_CSV: Path = RAW_DIR / "reddit_sample.csv"

# Ensure output directory exists at import time
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Model settings ────────────────────────────────────────────────────────────
SENTIMENT_MODEL: str = "distilbert-base-uncased-finetuned-sst-2-english"
TOXICITY_MODEL: str = "unitary/toxic-bert"

# Set to True to skip HF toxicity model and use keyword fallback instead
USE_KEYWORD_TOXICITY: bool = os.getenv("USE_KEYWORD_TOXICITY", "false").lower() == "true"

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_SUBREDDIT: str = "politics"
DEFAULT_QUERY: str = ""
DEFAULT_LIMIT: int = 100
