"""In-memory store of completed research runs (id -> Report).

Deliberately simple: a dict with insertion order. Swap for Redis/SQLite if runs need to
survive a restart — nothing else depends on the storage shape.
"""

from __future__ import annotations

import threading
import uuid

from tribunal.schema import Report


class RunStore:
    def __init__(self) -> None:
        self._runs: dict[str, Report] = {}
        self._lock = threading.Lock()

    def add(self, report: Report) -> str:
        run_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._runs[run_id] = report
        return run_id

    def get(self, run_id: str) -> Report | None:
        return self._runs.get(run_id)

    def list(self) -> list[dict]:
        with self._lock:
            items = list(self._runs.items())
        return [
            {
                "run_id": rid,
                "question": r.question,
                "created_at": r.created_at,
                "critic_enabled": r.critic_enabled,
                "status_counts": r.metrics.status_counts,
            }
            for rid, r in items
        ]
