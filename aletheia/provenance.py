"""ProvenanceLog — records every pipeline run for auditability.

This is the "Certification" layer from the AI Safety seminar.
One JSON file per run, saved to data/outputs/.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from aletheia.config import OUTPUT_DIR


class ProvenanceLog:
    def __init__(self) -> None:
        self.run_id: str = uuid.uuid4().hex[:12]
        self.started_at: str = datetime.now(timezone.utc).isoformat()
        self.steps: List[Dict[str, Any]] = []
        self._step_start: float = time.perf_counter()
        self._config: Dict[str, Any] = {}

    # ── Recording ─────────────────────────────────────────────────────────────

    def set_config(self, config: Dict[str, Any]) -> None:
        """Call once before record_step() to store run parameters."""
        self._config = config

    def record_step(self, agent_name: str, summary: Dict[str, Any]) -> None:
        now = time.perf_counter()
        elapsed = round(now - self._step_start, 3)
        self._step_start = now

        self.steps.append({
            "agent": agent_name,
            "elapsed_sec": elapsed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": self._serialisable(summary),
        })

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> Path:
        payload = {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "config": self._config,
            "steps": self.steps,
        }
        out_path = OUTPUT_DIR / f"provenance_{self.run_id}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Provenance] Saved → {out_path}")
        return out_path

    def last_path(self) -> Optional[Path]:
        """Return the path of the most recently saved provenance file."""
        files = sorted(OUTPUT_DIR.glob("provenance_*.json"), key=lambda p: p.stat().st_mtime)
        return files[-1] if files else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "config": self._config,
            "steps": self.steps,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _serialisable(obj: Any) -> Any:
        """Recursively convert non-JSON-serialisable types."""
        if isinstance(obj, dict):
            return {k: ProvenanceLog._serialisable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [ProvenanceLog._serialisable(v) for v in obj]
        if isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        return str(obj)
