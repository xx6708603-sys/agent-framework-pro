"""High-level agent facade wiring every subsystem together.

An :class:`Agent` owns a planner, executor handlers, an optional
tool sandbox, the three-tier memory, a budget and a trace recorder.
``run_task`` executes the full deterministic pipeline:

    plan (RulePlanner) -> execute (Executor) -> remember (episodic)
    -> report (ExecutionReport with cost + trace)

Built-in handlers are pure functions of the node payload and its
dependency outputs, which keeps every run reproducible:

* ``echo``  -- payload ``text`` (or the node title)
* ``upper`` -- upper-cased concatenation of dependency outputs
* ``join``  -- dependency outputs joined with ``" | "`` (sorted deps)
* ``sum``   -- payload ``value`` plus numeric dependency outputs
* ``tool``  -- invoke ``node.tool`` through the sandbox with the
  node payload as parameters
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Set

from .budget import Budget
from .clock import ManualClock
from .executor import ExecutionReport, Executor, Handler
from .memory import MemorySystem
from .planner import Node, RulePlanner
from .sandbox import Sandbox
from .trace import TraceRecorder


def _text_of(value: Any) -> str:
    return value if isinstance(value, str) else str(value)


def builtin_handlers(sandbox: Optional[Sandbox] = None,
                     caller_permissions: Optional[Set[str]] = None
                     ) -> Dict[str, Handler]:
    def echo(node: Node, deps: Dict[str, Any]) -> Any:
        return node.payload.get("text", node.title or node.id)

    def upper(node: Node, deps: Dict[str, Any]) -> Any:
        joined = " ".join(_text_of(deps[k]) for k in sorted(deps))
        return joined.upper()

    def join(node: Node, deps: Dict[str, Any]) -> Any:
        return " | ".join(_text_of(deps[k]) for k in sorted(deps))

    def total(node: Node, deps: Dict[str, Any]) -> Any:
        result = float(node.payload.get("value", 0))
        for key in sorted(deps):
            result += float(deps[key])
        return result

    def tool(node: Node, deps: Dict[str, Any]) -> Any:
        if sandbox is None or node.tool is None:
            raise RuntimeError("tool handler requires a sandbox and node.tool")
        return sandbox.invoke(node.tool, dict(node.payload),
                              caller_permissions=caller_permissions)

    return {"echo": echo, "upper": upper, "join": join,
            "sum": total, "tool": tool}


class Agent:
    """A single deterministic agent. Compose several agents by
    giving each its own handlers/sandbox/budget; coordination is the
    DAG itself (nodes may name handlers from any agent's registry
    when handlers are merged by the caller)."""

    def __init__(self, name: str = "agent",
                 sandbox: Optional[Sandbox] = None,
                 budget: Optional[Budget] = None,
                 memory: Optional[MemorySystem] = None,
                 clock: Optional[ManualClock] = None,
                 failure_policy: str = "skip",
                 extra_handlers: Optional[Dict[str, Handler]] = None,
                 caller_permissions: Optional[Set[str]] = None) -> None:
        self.name = name
        self.sandbox = sandbox
        self.budget = budget
        self.memory = memory if memory is not None else MemorySystem()
        self.clock = clock if clock is not None else ManualClock()
        self.failure_policy = failure_policy
        self.planner = RulePlanner()
        self.handlers = builtin_handlers(sandbox, caller_permissions)
        if extra_handlers:
            self.handlers.update(extra_handlers)
        self._task_counter = 0

    def run_task(self, task: str,
                 task_id: Optional[str] = None) -> ExecutionReport:
        """Plan and execute ``task`` end to end, recording the
        trajectory into episodic memory and the goal into working
        memory."""
        self._task_counter += 1
        tid = task_id or f"task-{self._task_counter}"
        self.memory.working.put("goal", task)
        dag = self.planner.plan(task)
        trace = TraceRecorder()
        executor = Executor(self.handlers, clock=self.clock,
                            failure_policy=self.failure_policy,
                            budget=self.budget, trace=trace)
        report = executor.run(dag)
        steps = [
            {"node": nid, "status": report.results[nid].status,
             "output": report.results[nid].output}
            for nid in sorted(report.results)
        ]
        self.memory.episodic.record(tid, steps, outcome=report.summary(),
                                    recorded_at=self.clock.now())
        self.memory.working.put("last_outcome", report.summary())
        return report
