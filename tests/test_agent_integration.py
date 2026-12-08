import unittest

import _bootstrap  # noqa: F401
from agent_framework_pro import (
    Agent, Budget, DAG, EvalCase, Evaluator, Executor, Node,
    Sandbox, ToolRegistry, ToolSpec, builtin_handlers, replay_trace,
)


class TestAgentEndToEnd(unittest.TestCase):
    def test_report_task_runs_full_pipeline(self):
        agent = Agent(name="researcher")
        report = agent.run_task("write a quarterly market report")
        self.assertEqual(report.succeeded, ["analyse", "gather", "verify", "write"])
        self.assertEqual(report.results["write"].output,
                         "WRITE A QUARTERLY MARKET REPORT | verified")
        # Working + episodic memory were updated.
        self.assertEqual(agent.memory.working.get("goal"),
                         "write a quarterly market report")
        episodes = agent.memory.episodic.retrieve_by_task("task-1")
        self.assertEqual(len(episodes), 1)
        self.assertEqual(len(episodes[0].steps), 4)

    def test_semicolon_task_chain(self):
        agent = Agent()
        report = agent.run_task("collect; clean; summarise")
        self.assertEqual(report.succeeded, ["step-1", "step-2", "step-3"])
        self.assertEqual(report.results["step-3"].output, "summarise")

    def test_agent_run_is_replayable(self):
        agent = Agent()
        report = agent.run_task("write a report")
        self.assertTrue(replay_trace(report.trace).matches(report.as_comparable()))

    def test_agent_respects_budget(self):
        agent = Agent(budget=Budget(max_calls=2))
        report = agent.run_task("write a report")
        self.assertTrue(report.circuit_broken)
        self.assertLess(len(report.succeeded), 4)

    def test_two_agents_same_task_same_result(self):
        first = Agent().run_task("write a report")
        second = Agent().run_task("write a report")
        self.assertEqual(first.as_comparable(), second.as_comparable())


class TestToolBackedNodes(unittest.TestCase):
    def test_node_can_invoke_sandboxed_tool(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            name="shout", handler=lambda p: p["text"].upper() + "!",
            schema={"type": "object", "required": ["text"],
                    "properties": {"text": {"type": "string"}}}))
        sandbox = Sandbox(registry, allowed_tools={"shout"})
        dag = DAG()
        dag.add_node(Node(id="call", handler="tool", tool="shout",
                          payload={"text": "hello"}))
        report = Executor(builtin_handlers(sandbox)).run(dag)
        self.assertEqual(report.results["call"].output, "HELLO!")

    def test_sandbox_refusal_is_isolated_to_its_node(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(name="shout", handler=lambda p: "x"))
        sandbox = Sandbox(registry, allowed_tools=set())  # nothing allowed
        dag = DAG()
        dag.add_node(Node(id="blocked", handler="tool", tool="shout", payload={}))
        dag.add_node(Node(id="fine", handler="echo", payload={"text": "ok"}))
        report = Executor(builtin_handlers(sandbox)).run(dag)
        self.assertEqual(report.results["blocked"].status, "failed")
        self.assertIn("not whitelisted", report.results["blocked"].error)
        self.assertEqual(report.results["fine"].output, "ok")


class TestEvalOverAgentOutput(unittest.TestCase):
    def test_evaluate_agent_outputs(self):
        agent = Agent()
        report = agent.run_task("write a report")
        cases = [
            EvalCase(id="write", input="report", expected=r"verified$",
                     scorer="regex", category="report"),
            EvalCase(id="gather", input="report", expected="write a report",
                     category="report"),
            EvalCase(id="analyse", input="report", expected="WRITE A REPORT",
                     category="report"),
        ]
        eval_report = Evaluator().evaluate(cases, report.outputs)
        self.assertEqual(eval_report.pass_rate, 1.0)
        self.assertIn("3/3 passed", eval_report.summary())


if __name__ == "__main__":
    unittest.main()
