"""Reproducible micro-benchmarks (stdlib only).

    PYTHONPATH=src python3 benchmarks/benchmark.py

Each benchmark reports the best of N repetitions measured with
``time.perf_counter`` on the local machine. Numbers depend on
hardware; the README quotes one measured run verbatim.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent_framework_pro import (  # noqa: E402
    DAG, EvalCase, Evaluator, Executor, Node, Sandbox, SemanticMemory,
    ToolRegistry, ToolSpec, builtin_handlers, replay_trace,
)


def best_of(fn, reps=5):
    best = None
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return best


def layered_dag(nodes: int, width: int = 10) -> DAG:
    dag = DAG()
    previous = []
    created = 0
    layer_index = 0
    while created < nodes:
        layer = []
        for j in range(min(width, nodes - created)):
            nid = f"L{layer_index}n{j}"
            dag.add_node(Node(id=nid, handler="echo", dependencies=tuple(previous),
                              payload={"text": nid}))
            layer.append(nid)
            created += 1
        previous = layer
        layer_index += 1
    return dag


def main() -> None:
    handlers = builtin_handlers()

    dag100 = layered_dag(100)
    t = best_of(lambda: Executor(handlers).run(dag100))
    print(f"execute 100-node DAG (layered, width 10): {t * 1000:.2f} ms")

    dag1000 = layered_dag(1000)
    t = best_of(lambda: Executor(handlers).run(dag1000), reps=3)
    print(f"execute 1000-node DAG (layered, width 10): {t * 1000:.2f} ms")

    t = best_of(lambda: dag1000.topological_layers())
    print(f"topological layers for 1000-node DAG: {t * 1000:.2f} ms")

    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="echo", handler=lambda p: p["text"],
        schema={"type": "object", "required": ["text"],
                "properties": {"text": {"type": "string", "maxLength": 100},
                               "n": {"type": "integer", "minimum": 0}},
                "additionalProperties": False}))
    sandbox = Sandbox(registry)

    def sandbox_batch():
        for i in range(1000):
            sandbox.invoke("echo", {"text": "hello", "n": i})

    t = best_of(sandbox_batch)
    print(f"1000 sandboxed tool calls (validated): {t * 1000:.2f} ms")

    memory = SemanticMemory()
    for i in range(1000):
        memory.put(f"fact-{i}", f"topic {i % 25} detail number {i} about agents")
    t = best_of(lambda: memory.search("agents topic detail", top_k=5))
    print(f"semantic search over 1000 entries: {t * 1000:.2f} ms")

    cases = [EvalCase(id=f"c{i}", input=i, expected=i * 2) for i in range(1000)]
    outputs = {f"c{i}": i * 2 for i in range(1000)}
    t = best_of(lambda: Evaluator().evaluate(cases, outputs))
    print(f"evaluate 1000 exact-match cases: {t * 1000:.2f} ms")

    report = Executor(handlers).run(dag100)
    t = best_of(lambda: replay_trace(report.trace))
    print(f"replay 100-node trace: {t * 1000:.2f} ms")


if __name__ == "__main__":
    main()
