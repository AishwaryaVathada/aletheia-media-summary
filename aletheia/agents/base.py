"""Base interface every agent must implement.

Adding a new agent:
    1. Create aletheia/agents/my_agent.py
    2. Subclass BaseAgent and implement run()
    3. Import it in agents/__init__.py
    4. Wire it into orchestrator.py

That's it — no orchestrator rewrites needed.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseAgent(ABC):
    name: str = "base"

    @abstractmethod
    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process input_data and return output_data.

        All agents share this contract:
          - Accept a dict, return a dict.
          - Downstream agents receive the merged output, so preserve all
            existing keys and add new ones rather than replacing the dict.
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
