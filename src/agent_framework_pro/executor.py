"""DAG executor: topological scheduling with deterministic merging.

Scheduling model
----------------
Execution proceeds in *layers* (see ``DAG.topological_layers``).
Nodes inside one layer have no dependencies on each other and are
therefore parallelisable. Two modes are offered:

* ``mode="simulated"`` (default): layer members run one by one in
  sorted id order. This models parallel execution while keeping the
  result merge trivially deterministic -- the mode used for traces,
  replays and tests.
* ``mode="thread"``: layer members run on a thread pool. Results are
  still merged in sorted id order, so the *report* is deterministic
  for pure handlers even though wall-clock interleavings are not.

Failure handling
----------------
* ``failure_policy="skip"``: a failed node's transitive dependents
  are skipped; unrelated branches keep running.
* ``failure_policy="fail_fast"``: after the layer in which a failure
  occurs, every not-yet-started node is cancelled.

Retries re-run a node up to ``node.retries`` extra times. A handler
exception is isolated to its node: it can never abort the executor
or corrupt a sibling's result. Budget exhaustion trips the circuit
breaker and cancels all remaining work cleanly.

Dynamic nodes: a handler may return a dict containing
``"__add_nodes__": [Node, ...]`` (or an ``on_node_complete``
callback may add nodes); newly added nodes join later layers.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from .budget import Budget, BudgetExceeded, CostReport
from .clock import ManualClock
from .planner import DAG, Node
from .trace import (
    EVENT_BUDGET, EVENT_CANCEL, EVENT_DYNAMIC, EVENT_FAILURE,
    EVENT_RETRY, EVENT_SKIP, EVENT_START, EVENT_SUCCESS, TraceRecorder,
)

# handler(node, dependency_outputs) -> output
Handler = Callable[[Node, Dict[str, Any]], Any]

STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"
STATUS_CANCELLED = "cancelled"


@dataclass
class NodeResult:
    node_id: str
    status: str
    output: Any = None
    error: Optional[str] = None
    attempts: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0


@dataclass
class ExecutionReport:
    results: Dict[str, NodeResult] = field(default_factory=dict)
    layers: List[List[str]] = field(default_factory=list)
    circuit_broken: bool = False
    cost: Optional[CostReport] = None
    trace: Optional[TraceRecorder] = None

    @property
    def succeeded(self) -> List[str]:
        return sorted(n for n, r in self.results.items() if r.status == STATUS_SUCCESS)

    @property
    def failed(self) -> List[str]:
        return sorted(n for n, r in self.results.items() if r.status == STATUS_FAILED)

    @property
    def outputs(self) -> Dict[str, Any]:
        return {n: self.results[n].output for n in self.succeeded}

    def as_comparable(self) -> Dict[str, Dict[str, Any]]:
        """Shape used for item-by-item replay comparison."""
        return {
            nid: {"status": r.status, "output": r.output}
            for nid, r in sorted(self.results.items())
        }

    def summary(self) -> str:
        counts: Dict[str, int] = {}
        for r in self.results.values():
            counts[r.status] = counts.get(r.status, 0) + 1
        parts = ", ".join(f"{k}={counts[k]}" for k in sorted(counts))
        return f"executed {len(self.results)} nodes ({parts})"


class Executor:
    def __init__(self, handlers: Dict[str, Handler],
                 clock: Optional[ManualClock] = None,
                 failure_policy: str = "skip",
                 budget: Optional[Budget] = None,
                 trace: Optional[TraceRecorder] = None,
                 mode: str = "simulated",
                 max_workers: int = 4) -> None:
        if failure_policy not in ("skip", "fail_fast"):
            raise ValueError("failure_policy must be 'skip' or 'fail_fast'")
        if mode not in ("simulated", "thread"):
            raise ValueError("mode must be 'simulated' or 'thread'")
        self.handlers = dict(handlers)
        self.clock = clock if clock is not None else ManualClock()
        self.failure_policy = failure_policy
        self.budget = budget
        self.trace = trace if trace is not None else TraceRecorder()
        self.mode = mode
        self.max_workers = max(1, max_workers)

    # -- public -------------------------------------------------------
    def run(self, dag: DAG,
            on_node_complete: Optional[Callable[[NodeResult, DAG], None]] = None
            ) -> ExecutionReport:
        report = ExecutionReport(trace=self.trace)
        finished: Set[str] = set()          # nodes with a final result
        succeeded: Set[str] = set()
        poisoned: Set[str] = set()          # failed/skipped: dependents skip
        stop = False                        # fail-fast / budget latch

        while True:
            pending = [nid for nid in dag.node_ids() if nid not in finished]
            if not pending:
                break

            if stop:
                for nid in sorted(pending):
                    self._finish(report, finished, NodeResult(
                        nid, STATUS_CANCELLED, attempts=0,
                        started_at=self.clock.now(), finished_at=self.clock.now()),
                        EVENT_CANCEL)
                break

            # Skip nodes whose dependencies can never succeed.
            newly_skipped = [
                nid for nid in sorted(pending)
                if any(dep in poisoned for dep in dag.get(nid).dependencies)
            ]
            if newly_skipped and self.failure_policy == "skip":
                for nid in newly_skipped:
                    poisoned.add(nid)
                    self._finish(report, finished, NodeResult(
                        nid, STATUS_SKIPPED, attempts=0,
                        started_at=self.clock.now(), finished_at=self.clock.now()),
                        EVENT_SKIP)
                continue

            ready = dag.ready_nodes(succeeded)
            ready = [nid for nid in ready if nid not in finished]
            if not ready:
                # Nothing can progress: remaining nodes depend on
                # failed nodes (fail_fast handled by `stop`) -- skip
                # them deterministically rather than deadlocking.
                for nid in sorted(pending):
                    poisoned.add(nid)
                    self._finish(report, finished, NodeResult(
                        nid, STATUS_SKIPPED, attempts=0,
                        started_at=self.clock.now(), finished_at=self.clock.now()),
                        EVENT_SKIP)
                break

            report.layers.append(list(ready))
            layer_results = self._run_layer(dag, ready, report)
            layer_failed = False
            for nid in ready:  # merge in sorted order: deterministic
                result = layer_results[nid]
                self._finish(report, finished, result, None)
                if result.status == STATUS_SUCCESS:
                    succeeded.add(nid)
                    self._absorb_dynamic_nodes(dag, result)
                else:
                    poisoned.add(nid)
                    layer_failed = True
                if on_node_complete is not None:
                    on_node_complete(result, dag)

            if report.circuit_broken:
                stop = True
            elif layer_failed and self.failure_policy == "fail_fast":
                stop = True

        if self.budget is not None:
            report.cost = self.budget.report()
        return report

    # -- internals ----------------------------------------------------
    def _finish(self, report: ExecutionReport, finished: Set[str],
                result: NodeResult, terminal_event: Optional[str]) -> None:
        report.results[result.node_id] = result
        finished.add(result.node_id)
        if terminal_event == EVENT_SKIP:
            self.trace.record(result.node_id, EVENT_SKIP,
                              attempt=0, timestamp=result.finished_at)
        elif terminal_event == EVENT_CANCEL:
            self.trace.record(result.node_id, EVENT_CANCEL,
                              attempt=0, timestamp=result.finished_at)

    def _absorb_dynamic_nodes(self, dag: DAG, result: NodeResult) -> None:
        output = result.output
        if isinstance(output, dict) and "__add_nodes__" in output:
            for new_node in output["__add_nodes__"]:
                if new_node.id not in dag:
                    dag.add_node(new_node)
                    self.trace.record(new_node.id, EVENT_DYNAMIC,
                                      attempt=0, timestamp=self.clock.now())

    def _run_layer(self, dag: DAG, ready: List[str],
                   report: ExecutionReport) -> Dict[str, NodeResult]:
        if self.mode == "thread" and len(ready) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {
                    nid: pool.submit(self._run_node, dag.get(nid), report)
                    for nid in ready
                }
                return {nid: futures[nid].result() for nid in ready}
        return {nid: self._run_node(dag.get(nid), report) for nid in ready}

    def _run_node(self, node: Node, report: ExecutionReport) -> NodeResult:
        handler = self.handlers.get(node.handler)
        started = self.clock.now()
        if handler is None:
            self.trace.record(node.id, EVENT_FAILURE, attempt=1, timestamp=started,
                              error=f"unknown handler: {node.handler!r}")
            return NodeResult(node.id, STATUS_FAILED, attempts=1,
                              error=f"unknown handler: {node.handler!r}",
                              started_at=started, finished_at=self.clock.now())

        dep_outputs = {
            dep: copy.deepcopy(report.results[dep].output)
            for dep in node.dependencies
        }

        if self.budget is not None:
            try:
                self.budget.charge(tokens=node.estimated_tokens,
                                   calls=node.estimated_calls, node_id=node.id)
            except BudgetExceeded as exc:
                report.circuit_broken = True
                self.trace.record(node.id, EVENT_BUDGET, attempt=0,
                                  timestamp=self.clock.now(), error=str(exc))
                return NodeResult(node.id, STATUS_CANCELLED, attempts=0,
                                  error=str(exc), started_at=started,
                                  finished_at=self.clock.now())

        attempts = 0
        last_error: Optional[str] = None
        while attempts <= node.retries:
            attempts += 1
            self.trace.record(node.id, EVENT_START, attempt=attempts,
                              timestamp=self.clock.now())
            try:
                output = handler(node, copy.deepcopy(dep_outputs))
            except Exception as exc:  # isolation: only this node fails
                last_error = f"{type(exc).__name__}: {exc}"
                if attempts <= node.retries:
                    self.trace.record(node.id, EVENT_RETRY, attempt=attempts,
                                      timestamp=self.clock.now(), error=last_error)
                    continue
                self.trace.record(node.id, EVENT_FAILURE, attempt=attempts,
                                  timestamp=self.clock.now(), error=last_error)
                return NodeResult(node.id, STATUS_FAILED, attempts=attempts,
                                  error=last_error, started_at=started,
                                  finished_at=self.clock.now())
            self.trace.record(node.id, EVENT_SUCCESS, attempt=attempts,
                              timestamp=self.clock.now(), output=output)
            return NodeResult(node.id, STATUS_SUCCESS, output=output,
                              attempts=attempts, started_at=started,
                              finished_at=self.clock.now())

        # pragma: no cover - loop always returns
        return NodeResult(node.id, STATUS_FAILED, attempts=attempts,
                          error=last_error, started_at=started,
                          finished_at=self.clock.now())
