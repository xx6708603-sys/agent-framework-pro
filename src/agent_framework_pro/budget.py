"""Per-task cost budgets with circuit breaking.

A :class:`Budget` caps total tokens and total calls for one task.
Charging beyond either cap trips the circuit breaker: the charge is
refused, ``circuit_broken`` becomes True, and every later charge is
refused immediately. The executor turns a tripped breaker into a
clean stop (remaining nodes are cancelled, finished work is kept).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


class BudgetExceeded(RuntimeError):
    """Raised when a charge would exceed the budget (or after the
    circuit breaker has already tripped)."""


@dataclass
class CostReport:
    max_tokens: Optional[int]
    max_calls: Optional[int]
    used_tokens: int
    used_calls: int
    circuit_broken: bool
    per_node_tokens: Dict[str, int] = field(default_factory=dict)
    per_node_calls: Dict[str, int] = field(default_factory=dict)

    @property
    def remaining_tokens(self) -> Optional[int]:
        return None if self.max_tokens is None else self.max_tokens - self.used_tokens

    @property
    def remaining_calls(self) -> Optional[int]:
        return None if self.max_calls is None else self.max_calls - self.used_calls

    @property
    def token_utilization(self) -> Optional[float]:
        if not self.max_tokens:
            return None
        return self.used_tokens / self.max_tokens

    def summary(self) -> str:
        return (
            f"tokens {self.used_tokens}/{self.max_tokens} "
            f"calls {self.used_calls}/{self.max_calls} "
            f"circuit_broken={self.circuit_broken}"
        )


class Budget:
    """Token/call budget for one task. ``None`` means unlimited."""

    def __init__(self, max_tokens: Optional[int] = None,
                 max_calls: Optional[int] = None) -> None:
        if max_tokens is not None and max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if max_calls is not None and max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        self.max_tokens = max_tokens
        self.max_calls = max_calls
        self.used_tokens = 0
        self.used_calls = 0
        self.circuit_broken = False
        self._per_node_tokens: Dict[str, int] = {}
        self._per_node_calls: Dict[str, int] = {}

    def can_afford(self, tokens: int = 0, calls: int = 1) -> bool:
        if self.circuit_broken:
            return False
        if self.max_tokens is not None and self.used_tokens + tokens > self.max_tokens:
            return False
        if self.max_calls is not None and self.used_calls + calls > self.max_calls:
            return False
        return True

    def charge(self, tokens: int = 0, calls: int = 1, node_id: Optional[str] = None) -> None:
        """Charge the budget. Raises :class:`BudgetExceeded` and trips
        the breaker if the charge does not fit; a refused charge is
        not partially applied."""
        if tokens < 0 or calls < 0:
            raise ValueError("charges must be >= 0")
        if not self.can_afford(tokens, calls):
            self.circuit_broken = True
            raise BudgetExceeded(
                f"budget exceeded: tokens {self.used_tokens}+{tokens} vs max "
                f"{self.max_tokens}, calls {self.used_calls}+{calls} vs max {self.max_calls}"
            )
        self.used_tokens += tokens
        self.used_calls += calls
        if node_id is not None:
            self._per_node_tokens[node_id] = self._per_node_tokens.get(node_id, 0) + tokens
            self._per_node_calls[node_id] = self._per_node_calls.get(node_id, 0) + calls

    def report(self) -> CostReport:
        return CostReport(
            max_tokens=self.max_tokens,
            max_calls=self.max_calls,
            used_tokens=self.used_tokens,
            used_calls=self.used_calls,
            circuit_broken=self.circuit_broken,
            per_node_tokens=dict(sorted(self._per_node_tokens.items())),
            per_node_calls=dict(sorted(self._per_node_calls.items())),
        )
