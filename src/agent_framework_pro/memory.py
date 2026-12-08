"""Three-tier memory: working, episodic and semantic.

* **Working memory** holds the current task's context under a size
  budget; when it overflows, the oldest entries are folded into a
  deterministic summary entry (compression) instead of being dropped
  silently.
* **Episodic memory** stores whole task trajectories (steps +
  outcome) and retrieves them by task id or keyword.
* **Semantic memory** stores key -> text facts and retrieves them by
  cosine similarity over deterministic hashed bag-of-words vectors
  (callers may also supply explicit vectors).

Everything is in-memory and deterministic: no embeddings service, no
randomness, ties broken by key.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+")
EMBED_DIM = 64


def embed_text(text: str, dim: int = EMBED_DIM) -> List[float]:
    """Deterministic hashed bag-of-words embedding.

    Each token is hashed (SHA-256, stable across processes -- unlike
    Python's salted ``hash``) into one of ``dim`` buckets; the vector
    is L2-normalised. Identical texts therefore have cosine
    similarity exactly 1.0.
    """
    vec = [0.0] * dim
    for token in _TOKEN_RE.findall(text.lower()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        vec[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimensions differ")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# Working memory
# ---------------------------------------------------------------------------

class WorkingMemory:
    """Current-task context with bounded size and compression.

    ``capacity`` bounds the number of live entries. When a ``put``
    would exceed it, the oldest half of the entries (at least one)
    are compressed into a single ``__summary__`` entry recording the
    folded keys, keeping recent context verbatim.
    """

    SUMMARY_KEY = "__summary__"

    def __init__(self, capacity: int = 16) -> None:
        if capacity < 2:
            raise ValueError("capacity must be >= 2")
        self.capacity = capacity
        self._entries: Dict[str, Any] = {}
        self._order: List[str] = []
        self.compression_count = 0

    def put(self, key: str, value: Any) -> None:
        if key == self.SUMMARY_KEY:
            raise ValueError("reserved key")
        if key not in self._entries:
            self._order.append(key)
        self._entries[key] = value
        if len(self._entries) > self.capacity:
            self.compress()

    def get(self, key: str, default: Any = None) -> Any:
        return self._entries.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def keys(self) -> List[str]:
        return list(self._order)

    def snapshot(self) -> Dict[str, Any]:
        return {k: self._entries[k] for k in self._order}

    def compress(self) -> None:
        """Fold the oldest entries into the summary entry."""
        live = [k for k in self._order if k != self.SUMMARY_KEY]
        fold_count = max(1, len(live) // 2)
        folded = live[:fold_count]
        if not folded:
            return
        prior = self._entries.get(self.SUMMARY_KEY, {"folded_keys": []})
        folded_keys = list(prior.get("folded_keys", [])) + folded
        for key in folded:
            del self._entries[key]
            self._order.remove(key)
        if self.SUMMARY_KEY not in self._order:
            self._order.insert(0, self.SUMMARY_KEY)
        self._entries[self.SUMMARY_KEY] = {
            "folded_keys": folded_keys,
            "note": f"{len(folded_keys)} earlier entries compressed",
        }
        self.compression_count += 1

    def clear(self) -> None:
        self._entries.clear()
        self._order.clear()


# ---------------------------------------------------------------------------
# Episodic memory
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    task_id: str
    steps: List[Dict[str, Any]] = field(default_factory=list)
    outcome: str = ""
    recorded_at: float = 0.0


class EpisodicMemory:
    """Append-only store of task trajectories."""

    def __init__(self) -> None:
        self._episodes: List[Episode] = []

    def record(self, task_id: str, steps: List[Dict[str, Any]],
               outcome: str = "", recorded_at: float = 0.0) -> Episode:
        ep = Episode(task_id=task_id, steps=[dict(s) for s in steps],
                     outcome=outcome, recorded_at=recorded_at)
        self._episodes.append(ep)
        return ep

    def retrieve_by_task(self, task_id: str) -> List[Episode]:
        return [e for e in self._episodes if e.task_id == task_id]

    def retrieve_by_keyword(self, keyword: str) -> List[Episode]:
        needle = keyword.lower()
        hits = []
        for ep in self._episodes:
            haystack = ep.outcome.lower() + " " + " ".join(
                str(s.get("node", "")) + " " + str(s.get("output", ""))
                for s in ep.steps
            ).lower()
            if needle in haystack:
                hits.append(ep)
        return hits

    def all(self) -> List[Episode]:
        return list(self._episodes)

    def __len__(self) -> int:
        return len(self._episodes)


# ---------------------------------------------------------------------------
# Semantic memory
# ---------------------------------------------------------------------------

class SemanticMemory:
    """Key -> text facts with cosine-similarity retrieval."""

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim
        self._texts: Dict[str, str] = {}
        self._vectors: Dict[str, List[float]] = {}

    def put(self, key: str, text: str) -> None:
        self._texts[key] = text
        self._vectors[key] = embed_text(text, self.dim)

    def put_vector(self, key: str, vector: List[float], text: str = "") -> None:
        if len(vector) != self.dim:
            raise ValueError(f"vector must have dimension {self.dim}")
        self._texts[key] = text
        self._vectors[key] = list(vector)

    def get(self, key: str) -> Optional[str]:
        return self._texts.get(key)

    def remove(self, key: str) -> bool:
        existed = key in self._texts
        self._texts.pop(key, None)
        self._vectors.pop(key, None)
        return existed

    def __len__(self) -> int:
        return len(self._texts)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        return self.search_vector(embed_text(query, self.dim), top_k)

    def search_vector(self, query_vector: List[float],
                      top_k: int = 3) -> List[Tuple[str, float]]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        scored = [
            (key, cosine_similarity(query_vector, vec))
            for key, vec in self._vectors.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


@dataclass
class MemorySystem:
    """The three tiers bundled for convenient wiring into an agent."""

    working: WorkingMemory = field(default_factory=WorkingMemory)
    episodic: EpisodicMemory = field(default_factory=EpisodicMemory)
    semantic: SemanticMemory = field(default_factory=SemanticMemory)
