"""End-to-end demo: plan -> execute -> evaluate -> replay.

Run from the repository root:

    PYTHONPATH=src python3 examples/demo.py

Everything is deterministic and offline: no LLM, no network.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent_framework_pro import (  # noqa: E402
    Agent, Budget, EvalCase, Evaluator, Sandbox, ToolRegistry, ToolSpec,
    replay_trace,
)


def main() -> None:
    # A sandboxed tool the agent may call.
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="word_count",
        handler=lambda p: len(p["text"].split()),
        schema={
            "type": "object",
            "required": ["text"],
            "properties": {"text": {"type": "string", "minLength": 1}},
            "additionalProperties": False,
        },
        description="Count words in a text",
    ))
    sandbox = Sandbox(registry, allowed_tools={"word_count"})

    agent = Agent(name="demo-agent", sandbox=sandbox,
                  budget=Budget(max_tokens=1000, max_calls=20))
    agent.memory.semantic.put("style", "reports should be short and factual")

    # 1) Plan + execute a report task (rule planner, parallel branch).
    report = agent.run_task("write a quarterly market report")
    print("== execution ==")
    print(report.summary())
    for layer in report.layers:
        print("layer:", ", ".join(layer))
    for nid in sorted(report.results):
        result = report.results[nid]
        print(f"{nid}: {result.status} -> {result.output!r}")

    # 2) Cost accounting.
    print("== cost ==")
    print(report.cost.summary())

    # 3) Sandboxed tool call (and a refused traversal attempt).
    print("== sandbox ==")
    print("word_count:", sandbox.invoke("word_count", {"text": "agents plan and act"}))
    try:
        sandbox.invoke("word_count", {"text": "../secret"})
    except Exception as exc:
        print("traversal refused:", type(exc).__name__)

    # 4) Memory retrieval.
    print("== memory ==")
    print("semantic search:", agent.memory.semantic.search("short factual reports"))
    print("episodes:", len(agent.memory.episodic.retrieve_by_task("task-1")))

    # 5) Evaluation over the agent's outputs.
    print("== evaluation ==")
    cases = [
        EvalCase(id="gather", input="report",
                 expected="write a quarterly market report"),
        EvalCase(id="write", input="report", expected=r"verified$",
                 scorer="regex"),
        EvalCase(id="analyse", input="report",
                 expected="WRITE A QUARTERLY MARKET REPORT"),
    ]
    eval_report = Evaluator().evaluate(cases, report.outputs)
    print(eval_report.summary())

    # 6) Deterministic replay: handlers are not re-run.
    print("== replay ==")
    replay = replay_trace(report.trace)
    print("replay matches original:", replay.matches(report.as_comparable()))


if __name__ == "__main__":
    main()
