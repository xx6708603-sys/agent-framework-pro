# agent-framework-pro

A deterministic, zero-dependency multi-agent framework for Python 3.11+.

Plan a task as a DAG of sub-tasks, execute it with topological scheduling,
run every tool call through a sandbox, remember across three memory tiers,
score results with rule-based evaluators, replay full execution traces
without re-running handlers, and stay inside a per-task token/call budget.

Everything is offline and reproducible: no LLM calls, no network, no
third-party packages, no wall-clock or unseeded randomness in core logic.
Time comes from an injected clock; the built-in rule planner decomposes
tasks deterministically, so the full pipeline runs end to end in tests,
in CI, and on an air-gapped machine. When you want a real model, plug it
in as a handler -- the framework treats handlers as plain callables.

## Quick start

```bash
git clone https://github.com/example/agent-framework-pro.git
cd agent-framework-pro
PYTHONPATH=src python3 examples/demo.py
```

Output (verbatim):

```text
== execution ==
executed 4 nodes (success=4)
layer: gather
layer: analyse, verify
layer: write
analyse: success -> 'WRITE A QUARTERLY MARKET REPORT'
gather: success -> 'write a quarterly market report'
verify: success -> 'verified'
write: success -> 'WRITE A QUARTERLY MARKET REPORT | verified'
== cost ==
tokens 0/1000 calls 4/20 circuit_broken=False
== sandbox ==
word_count: 4
traversal refused: SecurityError
== memory ==
semantic search: [('style', 0.6123724356957946)]
episodes: 1
== evaluation ==
3/3 passed (pass_rate=1.000, mean_score=1.000)
== replay ==
replay matches original: True
```

Or install it:

```bash
pip install .
```

```python
from agent_framework_pro import Agent, Budget

agent = Agent(budget=Budget(max_tokens=10_000, max_calls=50))
report = agent.run_task("write a quarterly market report")
print(report.summary())          # executed 4 nodes (success=4)
print(report.outputs["write"])   # WRITE A QUARTERLY MARKET REPORT | verified
```

## Architecture

```text
                          +----------------------+
   task text -----------> |  RulePlanner / DAG   |  nodes = sub-tasks
                          |  cycle detection     |  edges = dependencies
                          +----------+-----------+
                                     |  topological layers
                                     v
   +----------------+     +----------------------+     +----------------+
   |    Budget      |---->|      Executor        |---->| TraceRecorder  |
   | tokens / calls |     | layers, retries,     |     | every attempt  |
   | circuit break  |     | skip / fail-fast     |     +-------+--------+
   +----------------+     +----+------------+----+             |
                               |            |                  v
                               |            |          replay_trace()
                               v            v          (no handler re-runs)
                        +-----------+  +-----------+
                        | Handlers  |  |  Sandbox  | whitelist, permissions,
                        | (agents)  |  |  + tools  | schema, traversal, timeout
                        +-----+-----+  +-----------+
                              |
                              v
                  +-----------------------------+
                  |        MemorySystem         |
                  | working | episodic | semantic|
                  | context | history  | cosine  |
                  +-----------------------------+

   outputs ----------------> Evaluator (exact / regex / JSON / numeric)
                             -> EvalReport (pass rate, per-category, per-scorer)
```

## Feature matrix

| Area | Capability | Notes |
| --- | --- | --- |
| Planning | DAG with dependency edges | Deterministic layer order (sorted ids) |
| Planning | Dynamic node insertion | At build time, via handler output, or callback |
| Planning | Cycle detection | Reports a concrete cycle path; offending edge rolled back |
| Planning | Rule-based planner | Step chains, report pipeline, explicit step lists; no LLM needed |
| Execution | Topological scheduling | Dependencies always complete before dependents start |
| Execution | Parallel layers | Simulated-parallel (default) or thread pool; merge is deterministic |
| Execution | Failure policies | `skip` (dependents skipped) or `fail_fast` (remaining cancelled) |
| Execution | Retries | Per-node retry limit; every attempt traced |
| Execution | Exception isolation | A failing node/handler/tool never aborts siblings |
| Sandbox | Tool registry + whitelist | Unregistered or unlisted tools are refused |
| Sandbox | Permissions | Caller must hold every permission a tool requires |
| Sandbox | JSON-Schema subset | Types, required, enum, ranges, lengths, pattern, nested objects/arrays; errors carry paths like `$.address.zip` |
| Sandbox | Parameter interception | Path traversal (`../`, `..\`), absolute paths in path params, null bytes |
| Sandbox | Timeouts | Simulated latency vs. timeout on the injected clock; refused before the handler runs |
| Memory | Working memory | Bounded context; oldest entries compressed into a summary entry |
| Memory | Episodic memory | Task trajectories; retrieval by task id or keyword |
| Memory | Semantic memory | Key-value facts; cosine-similarity search over deterministic embeddings |
| Evaluation | Rule scorers | Exact, regex, JSON structure, numeric tolerance (absolute/relative) |
| Evaluation | Aggregate reports | Pass rate overall, per category and per scorer; crash isolation per case |
| Tracing | Full trace | Every start/retry/success/failure/skip/cancel; JSON round-trip |
| Tracing | Deterministic replay | Reconstructs results from events only; handlers never re-run; item-by-item diff vs. the original |
| Cost | Budgets | Per-task token/call caps, circuit breaker, per-node cost report |
| Determinism | Injected clock, sorted merges | Same inputs produce byte-identical traces |

## How it compares

An honest comparison. LangGraph and AutoGen are mature, model-centric
frameworks with large ecosystems; this project deliberately trades breadth
for determinism, auditability and zero dependencies.

| Dimension | agent-framework-pro | LangGraph | AutoGen |
| --- | --- | --- | --- |
| Runtime dependencies | None (Python stdlib only) | LangChain ecosystem packages | Several packages + model clients |
| Core model | Explicit DAG of sub-tasks with dependency edges | State graph with nodes/edges and checkpointing | Conversational agents exchanging messages |
| LLM required to run | No -- rule planner + pure handlers run fully offline | Practically yes for useful agents (graph itself is model-agnostic) | Yes -- agents are LLM-backed by design |
| Determinism | Byte-identical traces and replays by construction | Depends on model calls and node implementations | Depends on model calls and conversation flow |
| Tool safety | Built-in whitelist, permissions, schema validation, traversal interception, timeouts | Tool support via LangChain; validation is application-level | Tool/function calling; sandboxing is application-level |
| Replay | First-class: replay a trace without re-running handlers, diff item-by-item | Checkpointing enables state inspection/time-travel, not handler-free replay | Conversation history is inspectable; no deterministic replay |
| Cost control | Built-in token/call budget with circuit breaker | Application-level (callbacks/usage tracking) | Application-level (usage tracking) |
| Evaluation | Built-in rule scorers + aggregate reports | Via LangSmith or custom code | Via custom code / external tooling |
| Memory | Three built-in tiers (working/episodic/semantic) | Checkpointer + store abstractions | Memory components vary by version |
| Ecosystem & maturity | Small, single-purpose, new | Large ecosystem, production-proven | Large community, research-origin, fast-moving API |
| Best fit | Deterministic pipelines, offline testing, auditable automation, teaching | Complex stateful LLM workflows in production | Multi-agent conversation experiments |

If you need streaming LLM orchestration, human-in-the-loop interrupts or
a huge integration catalogue today, LangGraph or AutoGen will serve you
better. If you need a pipeline you can unit-test exhaustively, replay
exactly, and run with `pip install` doing nothing, this framework is
built for that.

## Performance

Measured with `benchmarks/benchmark.py` (best of repeated runs,
`time.perf_counter`, Python 3.12.3 on the development machine; your
numbers will differ by hardware):

```text
execute 100-node DAG (layered, width 10): 3.47 ms
execute 1000-node DAG (layered, width 10): 192.88 ms
topological layers for 1000-node DAG: 302.43 ms
1000 sandboxed tool calls (validated): 11.42 ms
semantic search over 1000 entries: 15.07 ms
evaluate 1000 exact-match cases: 1.35 ms
replay 100-node trace: 0.11 ms
```

Reproduce with:

```bash
PYTHONPATH=src python3 benchmarks/benchmark.py
```

Notes: handler bodies in these benchmarks are trivial (`echo`), so the
numbers measure framework overhead (scheduling, tracing, validation),
not model or tool latency. The 1000-node layered DAG is a stress shape
(each node depends on the whole previous layer); typical sparse graphs
schedule faster per node.

## Usage guide

### Build a plan by hand

```python
from agent_framework_pro import DAG, Executor, Node, builtin_handlers

dag = DAG()
dag.add_node(Node(id="fetch", handler="echo", payload={"text": "raw data"}))
dag.add_node(Node(id="clean", handler="upper", dependencies=("fetch",)))
dag.add_node(Node(id="report", handler="join", dependencies=("clean",),
                  retries=2, estimated_tokens=500))

report = Executor(builtin_handlers(), failure_policy="skip").run(dag)
assert report.outputs["report"] == "RAW DATA"
```

### Custom handlers

A handler is `handler(node, dependency_outputs) -> output`. Raise to
fail the node (retries apply); return `{"__add_nodes__": [Node(...)]}` to
grow the graph mid-run.

```python
from agent_framework_pro import builtin_handlers

def summarise(node, deps):
    return f"{len(deps['fetch'])} chars summarised"

handlers = {**builtin_handlers(), "summarise": summarise}
```

### Sandboxed tools

```python
from agent_framework_pro import Sandbox, SecurityError, ToolRegistry, ToolSpec

registry = ToolRegistry()
registry.register(ToolSpec(
    name="read_file",
    handler=lambda p: f"contents of {p['path']}",  # your real reader here
    schema={"type": "object", "required": ["path"],
            "properties": {"path": {"type": "string"}},
            "additionalProperties": False},
    permissions=frozenset({"fs:read"}),
    timeout_seconds=5.0,
))
sandbox = Sandbox(registry, allowed_tools={"read_file"})
print(sandbox.invoke("read_file", {"path": "docs/a.txt"}, {"fs:read"}))
try:
    sandbox.invoke("read_file", {"path": "../secret"}, {"fs:read"})
except SecurityError as exc:
    print("refused:", exc)
```

### Evaluation

```python
from agent_framework_pro import EvalCase, Evaluator

cases = [
    EvalCase(id="price", input="quote", expected=199.99,
             scorer="numeric_tolerance", scorer_params={"tolerance": 0.01}),
    EvalCase(id="shape", input="quote",
             expected={"symbol": "str", "price": "float"},
             scorer="json_structure"),
]
report = Evaluator().evaluate(cases, {"price": 199.995,
                                      "shape": {"symbol": "ACME", "price": 1.5}})
print(report.summary())
```

### Replay

```python
from agent_framework_pro import replay_trace

replay = replay_trace(report.trace)
assert replay.matches(report.as_comparable())  # handlers were not re-run
```

## Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The suite covers scheduling order, parallel-merge determinism, cycle
detection, both failure policies, retries, sandbox refusals (whitelist,
permissions, schema paths, traversal, timeout), all three memory tiers,
every scorer, replay consistency, budget circuit-breaking, exception
isolation, and random DAGs checked against an independent topological
reference implementation.

## Project layout

```text
src/agent_framework_pro/
  planner.py     DAG, Node, RulePlanner, cycle detection
  executor.py    topological executor, retries, failure policies
  sandbox.py     tool registry, schema validation, interception, timeouts
  memory.py      working / episodic / semantic memory
  evaluation.py  EvalCase, rule scorers, aggregate reports
  trace.py       TraceRecorder, deterministic replay
  budget.py      token/call budgets, circuit breaker, cost reports
  agent.py       Agent facade + built-in handlers
  clock.py       injected deterministic clocks
examples/demo.py        end-to-end demo (output quoted above)
benchmarks/benchmark.py reproducible micro-benchmarks
tests/                  unittest suite (one file per subsystem)
```

## Roadmap

- [ ] Async executor mode (`asyncio`) with the same deterministic merge
- [ ] Persistent episodic/semantic memory backends (SQLite, JSON files)
- [ ] Pluggable embedding providers behind the semantic-memory interface
- [ ] LLM planner adapter (optional dependency) producing the same DAG type
- [ ] Trace diffing tool: compare two runs node-by-node from the CLI
- [ ] Graph visualisation export (DOT / Mermaid) from a DAG or a trace
- [ ] Streaming partial results from the executor

## Design principles

1. **Determinism first.** Sorted merges, injected clocks, deep-copied
   trace outputs. If two runs differ, that is a bug, and replay proves it.
2. **No hidden I/O.** The core never touches the network, the filesystem
   or the wall clock. Handlers and tools may; the framework will not.
3. **Refuse early, isolate always.** Sandbox checks run before handlers;
   any exception is contained to its node, case or tool call.
4. **Zero dependencies.** The standard library is enough, and every line
   of behaviour stays auditable in this repository.

## License

MIT. See [LICENSE](LICENSE).
