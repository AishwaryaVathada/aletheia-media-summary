# Aletheia — Reddit Sentiment & Trend Analysis

A multi-agent system that fetches Reddit posts, scrubs PII, runs sentiment analysis via a local Hugging Face model, builds an author interaction graph, and displays everything in a Gradio dashboard. Built as a portfolio piece synthesising three AI seminars: **Agentic AI** (multi-agent orchestration), **Social Network Analysis** (graph + text), and **AI Safety** (evaluation, safeguards, certification).

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Gradio UI (app.py)                      │
│  Tab 1: Run Analysis  │ Tab 2: Graph │ Tab 3: Provenance │
└───────────────────────┬─────────────────────────────────┘
                        │
              ┌─────────▼──────────┐
              │  TrendLensOrchestrator  │   orchestrator.py
              └──┬───┬───┬────┬────┘
                 │   │   │    │
         ┌───────┘   │   │    └──────────────┐
         ▼           ▼   ▼                   ▼
  RedditFetcher  SafetyAgent  SentimentAgent  GraphAgent
  (fetcher.py)  (safety.py)  (sentiment.py)  (graph.py)
      │              │              │              │
  PRAW / CSV    PII regex +    DistilBERT      NetworkX +
  fallback      toxic-bert     SST-2           Louvain
                (or keywords)                          │
                     │                                 ▼
                     └─────────── ProvenanceLog ───────┘
                                  (provenance.py)
                                  Certification layer
```

**Seminar mappings**
| Seminar | Component |
|---|---|
| Agentic AI | `orchestrator.py` — chains agents via standard `.run()` interface |
| Social Network Analysis | `agents/graph.py` — reply graph + Louvain community detection |
| AI Safety | `agents/safety.py` (Safeguard/Evaluation) + `provenance.py` (Certification) |

---

## Setup (Windows Git Bash)

```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt

# Generate offline sample data (required if you have no Reddit credentials)
python scripts/generate_sample_data.py

# Launch the Gradio app
python app.py
```

Open the URL shown in the terminal (usually `http://127.0.0.1:7860`).

> **First run note:** The sentiment model (~250 MB) and optionally the toxicity model (~400 MB) will be downloaded automatically from Hugging Face. Subsequent runs use the local cache.

---

## Optional: Reddit API credentials

1. Go to <https://www.reddit.com/prefs/apps> and create a **script** app.
2. Copy `.env.example` to `.env` and fill in `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT`.
3. Restart `app.py`. The fetcher will switch to live mode automatically.

---

## How to add a new agent

Drop a new file in `aletheia/agents/`, subclass `BaseAgent`, implement `.run()`, and wire it into the orchestrator. Example — a new "Emotion" analyser:

```python
# aletheia/agents/emotion.py
from .base import BaseAgent
from transformers import pipeline

class EmotionAgent(BaseAgent):
    name = "emotion"
    _pipe = None

    def __init__(self):
        if EmotionAgent._pipe is None:
            EmotionAgent._pipe = pipeline("text-classification",
                                          model="j-hartmann/emotion-english-distilroberta-base")

    def run(self, input_data):
        posts = input_data.get("posts", [])
        for post in posts:
            result = self._pipe(post["body"][:512])[0]
            post["emotion"] = result["label"]
        return {**input_data, "posts": posts}
```

Then in `orchestrator.py`:

```python
from aletheia.agents.emotion import EmotionAgent
# ...
self.emotion = EmotionAgent()
# ...
data = self.emotion.run(data)          # add after sentiment step
self.provenance.record_step("emotion", {"sample": data["posts"][0].get("emotion")})
```

---

## Running tests

```bash
python -m pytest tests/ -v
```

Tests cover individual agent output shapes and a full end-to-end orchestrator run on the sample CSV.

---

## Project layout

```
aletheia/
├── aletheia/
│   ├── agents/
│   │   ├── base.py       # BaseAgent interface
│   │   ├── fetcher.py    # RedditFetcher (PRAW + CSV fallback)
│   │   ├── safety.py     # PII scrubbing + toxicity filter
│   │   ├── sentiment.py  # DistilBERT SST-2 sentiment
│   │   └── graph.py      # NetworkX + Louvain community detection
│   ├── orchestrator.py   # Linear pipeline wiring
│   ├── provenance.py     # JSON audit log per run
│   └── config.py         # Typed config from .env
├── app.py                # Gradio UI
├── scripts/
│   └── generate_sample_data.py
├── data/
│   ├── raw/              # sample CSV
│   └── outputs/          # provenance JSON logs
├── tests/
│   └── test_agents.py
├── requirements.txt
└── .env.example
```
