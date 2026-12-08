"""Full-fidelity execution traces and deterministic replay.

Every executor attempt is recorded as a :class:`TraceEvent`.
Replaying a trace reconstructs each node's final status and output
purely from the recorded events -- real handlers are never re-run --
so a replay can be diffed item-by-item against the original run to
prove the run was deterministic and the trace is complete.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

EVENT_START = "start"
EVENT_SUCCESS = "success"
EVENT_FAILURE = "failure"
EVENT_RETRY = "retry"
EVENT_SKIP = "skip"
EVENT_CANCEL = "cancel"
EVENT_BUDGET = "budget_exceeded"
EVENT_DYNAMIC = "dynamic_node_added"

FINAL_STATUSES = ("success", "failed", "skipped", "cancelled")


@dataclass
class TraceEvent:
    seq: int
    node_id: str
    event: str
    attempt: int = 1
    timestamp: float = 0.0
    output: Any = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "node_id": self.node_id,
            "event": self.event,
            "attempt": self.attempt,
            "timestamp": self.timestamp,
            "output": self.output,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraceEvent":
        return cls(
            seq=int(data["seq"]), node_id=str(data["node_id"]),
            event=str(data["event"]), attempt=int(data.get("attempt", 1)),
            timestamp=float(data.get("timestamp", 0.0)),
            output=data.get("output"), error=data.get("error"),
        )


class TraceRecorder:
    """Append-only recorder. Outputs are deep-copied on record so
    later mutation by a handler cannot rewrite history."""

    def __init__(self) -> None:
        self._events: List[TraceEvent] = []

    def record(self, node_id: str, event: str, attempt: int = 1,
               timestamp: float = 0.0, output: Any = None,
               error: Optional[str] = None) -> TraceEvent:
        ev = TraceEvent(
            seq=len(self._events), node_id=node_id, event=event,
            attempt=attempt, timestamp=timestamp,
            output=copy.deepcopy(output), error=error,
        )
        self._events.append(ev)
        return ev

    @property
    def events(self) -> List[TraceEvent]:
        return list(self._events)

    def events_for(self, node_id: str) -> List[TraceEvent]:
        return [e for e in self._events if e.node_id == node_id]

    def to_dict(self) -> Dict[str, Any]:
        return {"events": [e.to_dict() for e in self._events]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraceRecorder":
        rec = cls()
        rec._events = [TraceEvent.from_dict(e) for e in data.get("events", [])]
        return rec

    @classmethod
    def from_json(cls, text: str) -> "TraceRecorder":
        return cls.from_dict(json.loads(text))


@dataclass
class ReplayResult:
    """Per-node final outcome reconstructed from a trace."""
    results: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def status_of(self, node_id: str) -> Optional[str]:
        entry = self.results.get(node_id)
        return entry["status"] if entry else None

    def output_of(self, node_id: str) -> Any:
        entry = self.results.get(node_id)
        return entry["output"] if entry else None

    def matches(self, original: Dict[str, Dict[str, Any]]) -> bool:
        """Item-by-item comparison against an original run's
        ``{node_id: {"status": ..., "output": ...}}`` mapping."""
        if set(self.results) != set(original):
            return False
        for nid, mine in self.results.items():
            theirs = original[nid]
            if mine["status"] != theirs["status"]:
                return False
            if mine["output"] != theirs["output"]:
                return False
        return True


def replay_trace(trace: TraceRecorder) -> ReplayResult:
    """Reconstruct final per-node results from recorded events only.

    No handler, tool or clock is touched: this is a pure fold over
    the event log, which is exactly what makes replay deterministic.
    """
    results: Dict[str, Dict[str, Any]] = {}
    attempts: Dict[str, int] = {}
    for ev in trace.events:
        if ev.event == EVENT_START:
            attempts[ev.node_id] = max(attempts.get(ev.node_id, 0), ev.attempt)
        elif ev.event == EVENT_SUCCESS:
            results[ev.node_id] = {
                "status": "success",
                "output": copy.deepcopy(ev.output),
                "attempts": ev.attempt,
            }
        elif ev.event == EVENT_FAILURE:
            results[ev.node_id] = {
                "status": "failed",
                "output": None,
                "attempts": ev.attempt,
                "error": ev.error,
            }
        elif ev.event == EVENT_SKIP:
            results[ev.node_id] = {
                "status": "skipped", "output": None,
                "attempts": attempts.get(ev.node_id, 0),
            }
        elif ev.event in (EVENT_CANCEL, EVENT_BUDGET):
            # Budget cancellation is a form of cancellation; keep the
            # first terminal state if one was already recorded.
            if ev.node_id not in results:
                results[ev.node_id] = {
                    "status": "cancelled", "output": None,
                    "attempts": attempts.get(ev.node_id, 0),
                }
    return ReplayResult(results=dict(sorted(results.items())))
