"""Task planning: decomposition of a task into a DAG of sub-tasks.

Nodes are sub-tasks, edges are dependencies (``B`` depends on ``A``
means ``A`` must finish before ``B`` may start). The DAG supports
dynamic node insertion at any time (including mid-execution) and
rejects cycles with a descriptive error.

The built-in :class:`RulePlanner` is a deterministic, rule-based
planner: no LLM, no network, no randomness. It exists so the full
pipeline (plan -> execute -> evaluate -> replay) can run end to end
offline and in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


class CycleError(ValueError):
    """Raised when a dependency would create a cycle in the DAG."""

    def __init__(self, cycle: List[str]) -> None:
        self.cycle = list(cycle)
        super().__init__("dependency cycle detected: " + " -> ".join(self.cycle))


class DuplicateNodeError(ValueError):
    """Raised when adding a node whose id already exists."""


class UnknownNodeError(KeyError):
    """Raised when referencing a node id that does not exist."""


@dataclass(frozen=True)
class Node:
    """One sub-task in a plan.

    ``handler`` names the callable the executor will look up.
    ``dependencies`` lists node ids that must succeed first.
    ``retries`` is the number of *additional* attempts after the first.
    ``estimated_tokens`` / ``estimated_calls`` feed the cost budget.
    """

    id: str
    title: str = ""
    handler: str = "echo"
    dependencies: Tuple[str, ...] = ()
    payload: Dict[str, Any] = field(default_factory=dict)
    retries: int = 0
    tool: Optional[str] = None
    estimated_tokens: int = 0
    estimated_calls: int = 1

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError("node id must be a non-empty string")
        if self.retries < 0:
            raise ValueError("retries must be >= 0")
        if self.id in self.dependencies:
            raise CycleError([self.id, self.id])


class DAG:
    """A directed acyclic graph of :class:`Node` objects.

    Insertion order is preserved, but every traversal result is
    sorted by node id within a layer, so scheduling is deterministic
    regardless of insertion order.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, Node] = {}

    # -- construction -------------------------------------------------
    def add_node(self, node: Node) -> Node:
        """Add ``node``. Dependencies must already exist (add parents
        first, or use :meth:`add_dependency` afterwards)."""
        if node.id in self._nodes:
            raise DuplicateNodeError(f"duplicate node id: {node.id!r}")
        for dep in node.dependencies:
            if dep not in self._nodes:
                raise UnknownNodeError(f"unknown dependency {dep!r} for node {node.id!r}")
        self._nodes[node.id] = node
        self._assert_acyclic()
        return node

    def add_dependency(self, node_id: str, depends_on: str) -> None:
        """Make ``node_id`` depend on ``depends_on``; raises
        :class:`CycleError` (leaving the DAG unchanged) if that would
        close a cycle."""
        if node_id not in self._nodes:
            raise UnknownNodeError(node_id)
        if depends_on not in self._nodes:
            raise UnknownNodeError(depends_on)
        old = self._nodes[node_id]
        if depends_on in old.dependencies:
            return
        new = Node(
            id=old.id, title=old.title, handler=old.handler,
            dependencies=old.dependencies + (depends_on,),
            payload=dict(old.payload), retries=old.retries, tool=old.tool,
            estimated_tokens=old.estimated_tokens,
            estimated_calls=old.estimated_calls,
        )
        self._nodes[node_id] = new
        try:
            self._assert_acyclic()
        except CycleError:
            self._nodes[node_id] = old  # roll back
            raise

    # -- queries ------------------------------------------------------
    def __contains__(self, node_id: str) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def get(self, node_id: str) -> Node:
        try:
            return self._nodes[node_id]
        except KeyError:
            raise UnknownNodeError(node_id) from None

    def node_ids(self) -> List[str]:
        return sorted(self._nodes)

    def nodes(self) -> List[Node]:
        return [self._nodes[i] for i in self.node_ids()]

    def dependents(self, node_id: str) -> List[str]:
        """Nodes that directly depend on ``node_id``, sorted."""
        return sorted(n.id for n in self._nodes.values() if node_id in n.dependencies)

    def descendants(self, node_id: str) -> Set[str]:
        """All transitive dependents of ``node_id``."""
        seen: Set[str] = set()
        stack = list(self.dependents(node_id))
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(self.dependents(cur))
        return seen

    # -- ordering -----------------------------------------------------
    def _assert_acyclic(self) -> None:
        # Kahn's algorithm; leftovers imply a cycle. Then extract one
        # concrete cycle path for the error message via DFS.
        indegree = {nid: 0 for nid in self._nodes}
        for node in self._nodes.values():
            indegree[node.id] = len(node.dependencies)
        queue = sorted(nid for nid, d in indegree.items() if d == 0)
        visited = 0
        while queue:
            cur = queue.pop(0)
            visited += 1
            for nxt in self.dependents(cur):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
            queue.sort()
        if visited != len(self._nodes):
            raise CycleError(self._find_cycle())

    def _find_cycle(self) -> List[str]:
        WHITE, GREY, BLACK = 0, 1, 2
        colour = {nid: WHITE for nid in self._nodes}
        path: List[str] = []

        def dfs(nid: str) -> Optional[List[str]]:
            colour[nid] = GREY
            path.append(nid)
            for dep in sorted(self._nodes[nid].dependencies):
                if colour[dep] == GREY:
                    start = path.index(dep)
                    return path[start:] + [dep]
                if colour[dep] == WHITE:
                    found = dfs(dep)
                    if found:
                        return found
            path.pop()
            colour[nid] = BLACK
            return None

        for nid in sorted(self._nodes):
            if colour[nid] == WHITE:
                found = dfs(nid)
                if found:
                    return found
        return []  # pragma: no cover - unreachable when called after Kahn fails

    def topological_layers(self) -> List[List[str]]:
        """Nodes grouped into layers: every node's dependencies live
        in strictly earlier layers. Ids are sorted within a layer,
        so the result is fully deterministic."""
        self._assert_acyclic()
        remaining = set(self._nodes)
        done: Set[str] = set()
        layers: List[List[str]] = []
        while remaining:
            layer = sorted(
                nid for nid in remaining
                if all(dep in done for dep in self._nodes[nid].dependencies)
            )
            if not layer:  # pragma: no cover - guarded by _assert_acyclic
                raise CycleError(self._find_cycle())
            layers.append(layer)
            done.update(layer)
            remaining.difference_update(layer)
        return layers

    def topological_order(self) -> List[str]:
        """A flat deterministic topological order (layer by layer)."""
        return [nid for layer in self.topological_layers() for nid in layer]

    def ready_nodes(self, completed: Iterable[str]) -> List[str]:
        """Sorted ids whose dependencies are all in ``completed`` and
        which are not themselves completed."""
        done = set(completed)
        return sorted(
            nid for nid, node in self._nodes.items()
            if nid not in done and all(dep in done for dep in node.dependencies)
        )


class RulePlanner:
    """Deterministic rule-based planner (no LLM required).

    Rules, applied in order:

    1. If the task text contains ``;`` it is split into steps; each
       step becomes a node depending on the previous step.
    2. If the task mentions "report", a gather -> analyse -> write
       pipeline is produced (with a parallel "verify" branch).
    3. Otherwise a single node is produced.

    ``plan_steps`` accepts an explicit list of step dicts for callers
    that already know the decomposition.
    """

    def plan(self, task: str) -> DAG:
        text = (task or "").strip()
        if not text:
            raise ValueError("task must be non-empty")
        dag = DAG()
        if ";" in text:
            steps = [s.strip() for s in text.split(";") if s.strip()]
            prev: Optional[str] = None
            for i, step in enumerate(steps, start=1):
                nid = f"step-{i}"
                dag.add_node(Node(
                    id=nid, title=step, handler="echo",
                    dependencies=(prev,) if prev else (),
                    payload={"text": step},
                ))
                prev = nid
            return dag
        lower = text.lower()
        if "report" in lower:
            dag.add_node(Node(id="gather", title="Gather source material",
                              handler="echo", payload={"text": text}))
            dag.add_node(Node(id="analyse", title="Analyse gathered material",
                              handler="upper", dependencies=("gather",)))
            dag.add_node(Node(id="verify", title="Verify facts",
                              handler="echo", dependencies=("gather",),
                              payload={"text": "verified"}))
            dag.add_node(Node(id="write", title="Write the report",
                              handler="join", dependencies=("analyse", "verify")))
            return dag
        dag.add_node(Node(id="task", title=text, handler="echo",
                          payload={"text": text}))
        return dag

    def plan_steps(self, steps: List[Dict[str, Any]]) -> DAG:
        """Build a DAG from explicit step dicts with keys:
        ``id``, optional ``title``, ``handler``, ``depends_on`` (list),
        ``payload``, ``retries``, ``tool``, ``estimated_tokens``."""
        dag = DAG()
        for step in steps:
            dag.add_node(Node(
                id=str(step["id"]),
                title=str(step.get("title", "")),
                handler=str(step.get("handler", "echo")),
                dependencies=tuple(step.get("depends_on", ())),
                payload=dict(step.get("payload", {})),
                retries=int(step.get("retries", 0)),
                tool=step.get("tool"),
                estimated_tokens=int(step.get("estimated_tokens", 0)),
                estimated_calls=int(step.get("estimated_calls", 1)),
            ))
        return dag
