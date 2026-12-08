# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-08

### Added

- DAG planner with dynamic node insertion, dependency edges and
  cycle detection that reports a concrete cycle path and rolls back
  the offending edge.
- Deterministic rule-based planner (`RulePlanner`): semicolon step
  chains, a report pipeline with a parallel verification branch, and
  explicit step lists. No LLM or network access required.
- Executor with topological layer scheduling, simulated-parallel and
  thread-pool modes with deterministic result merging, retry limits,
  `skip` / `fail_fast` failure-propagation policies, per-node
  exception isolation and mid-run dynamic node insertion.
- Tool sandbox: explicit registry, whitelist, per-tool permission
  requirements, a JSON-Schema subset validator with precise error
  paths (`$.address.zip`), path-traversal / absolute-path / null-byte
  interception, simulated-latency timeouts on an injected clock, and
  wrapped handler exceptions.
- Three-tier memory: working memory with bounded size and
  deterministic compression into a summary entry; episodic memory
  with retrieval by task id and keyword; semantic memory with
  hashed bag-of-words embeddings and cosine-similarity search.
- Evaluation: `EvalCase`, exact / regex / JSON-structure /
  numeric-tolerance scorers, and aggregate reports with overall,
  per-category and per-scorer pass rates.
- Full execution traces (JSON round-trippable) and deterministic
  replay that reconstructs results from events only, without
  re-running handlers.
- Per-task token/call budgets with a circuit breaker and per-node
  cost reports.
- `Agent` facade wiring planner, executor, sandbox, memory, budget
  and trace into one `run_task` call, plus pure built-in handlers.
- Test suite (unittest, multiple files), runnable demo and
  micro-benchmarks.
