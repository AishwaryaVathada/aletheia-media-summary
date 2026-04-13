from .base import BaseAgent
from .fetcher import RedditFetcher
from .safety import SafetyAgent
from .sentiment import SentimentAgent
from .graph import GraphAgent

# To add a new agent: create agents/my_agent.py, subclass BaseAgent,
# import it here, and wire it into orchestrator.py.
__all__ = ["BaseAgent", "RedditFetcher", "SafetyAgent", "SentimentAgent", "GraphAgent"]
