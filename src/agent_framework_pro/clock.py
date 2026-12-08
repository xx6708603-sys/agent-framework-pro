"""Deterministic clocks.

The framework never reads wall-clock time directly in its core logic.
All time-dependent behaviour (timestamps, simulated tool latency,
timeouts) goes through an injected clock so that runs are fully
reproducible: same inputs + same clock schedule => same outputs.
"""

from __future__ import annotations


class ManualClock:
    """A clock that only moves when explicitly advanced.

    Time is measured in abstract seconds (floats). ``now()`` never
    changes on its own, which makes traces and timeout behaviour
    byte-for-byte reproducible across runs and machines.
    """

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, delta: float) -> float:
        if delta < 0:
            raise ValueError("clock cannot move backwards")
        self._now += float(delta)
        return self._now

    def set(self, value: float) -> float:
        if value < self._now:
            raise ValueError("clock cannot move backwards")
        self._now = float(value)
        return self._now


class TickClock(ManualClock):
    """ManualClock that advances by a fixed tick on every ``now()`` call
    after the first, giving monotonically increasing timestamps for
    trace events without any wall-clock dependence."""

    def __init__(self, start: float = 0.0, tick: float = 1.0) -> None:
        super().__init__(start)
        self._tick = float(tick)
        self._calls = 0

    def now(self) -> float:
        value = self._now
        self._calls += 1
        self._now += self._tick
        return value
