import unittest

import _bootstrap  # noqa: F401
from agent_framework_pro import (
    Budget, BudgetExceeded, DAG, Executor, Node, builtin_handlers,
)


class TestBudgetUnit(unittest.TestCase):
    def test_charge_and_report(self):
        budget = Budget(max_tokens=100, max_calls=5)
        budget.charge(tokens=30, calls=1, node_id="a")
        budget.charge(tokens=20, calls=2, node_id="b")
        report = budget.report()
        self.assertEqual(report.used_tokens, 50)
        self.assertEqual(report.used_calls, 3)
        self.assertEqual(report.remaining_tokens, 50)
        self.assertEqual(report.remaining_calls, 2)
        self.assertAlmostEqual(report.token_utilization, 0.5)
        self.assertEqual(report.per_node_tokens, {"a": 30, "b": 20})
        self.assertFalse(report.circuit_broken)

    def test_exact_limit_is_affordable(self):
        budget = Budget(max_tokens=10, max_calls=1)
        budget.charge(tokens=10, calls=1)
        self.assertFalse(budget.circuit_broken)

    def test_over_limit_trips_breaker_and_refuses_charge(self):
        budget = Budget(max_tokens=10)
        with self.assertRaises(BudgetExceeded):
            budget.charge(tokens=11)
        self.assertTrue(budget.circuit_broken)
        self.assertEqual(budget.used_tokens, 0)  # refused charge not applied
        with self.assertRaises(BudgetExceeded):
            budget.charge(tokens=1)  # breaker stays tripped

    def test_call_limit(self):
        budget = Budget(max_calls=2)
        budget.charge(calls=1)
        budget.charge(calls=1)
        with self.assertRaises(BudgetExceeded):
            budget.charge(calls=1)

    def test_unlimited_budget_never_trips(self):
        budget = Budget()
        budget.charge(tokens=10**9, calls=10**6)
        self.assertFalse(budget.circuit_broken)
        self.assertIsNone(budget.report().remaining_tokens)

    def test_negative_values_rejected(self):
        with self.assertRaises(ValueError):
            Budget(max_tokens=-1)
        with self.assertRaises(ValueError):
            Budget().charge(tokens=-5)


class TestBudgetInExecutor(unittest.TestCase):
    def _chain(self, n=4, tokens_each=10):
        dag = DAG()
        prev = None
        for i in range(n):
            nid = f"s{i}"
            dag.add_node(Node(id=nid, handler="echo",
                              dependencies=(prev,) if prev else (),
                              payload={"text": nid},
                              estimated_tokens=tokens_each))
            prev = nid
        return dag

    def test_circuit_breaker_stops_execution_cleanly(self):
        budget = Budget(max_tokens=25)  # affords s0, s1; s2 would exceed
        report = Executor(builtin_handlers(), budget=budget).run(self._chain())
        self.assertTrue(report.circuit_broken)
        self.assertEqual(report.results["s0"].status, "success")
        self.assertEqual(report.results["s1"].status, "success")
        self.assertEqual(report.results["s2"].status, "cancelled")
        self.assertEqual(report.results["s3"].status, "cancelled")
        self.assertEqual(report.cost.used_tokens, 20)
        self.assertTrue(report.cost.circuit_broken)

    def test_finished_work_is_kept_after_break(self):
        budget = Budget(max_calls=1)
        report = Executor(builtin_handlers(), budget=budget).run(self._chain())
        self.assertEqual(report.outputs, {"s0": "s0"})

    def test_ample_budget_runs_everything(self):
        budget = Budget(max_tokens=1000, max_calls=100)
        report = Executor(builtin_handlers(), budget=budget).run(self._chain())
        self.assertFalse(report.circuit_broken)
        self.assertEqual(len(report.succeeded), 4)
        self.assertEqual(report.cost.per_node_calls,
                         {"s0": 1, "s1": 1, "s2": 1, "s3": 1})

    def test_no_budget_means_no_cost_report(self):
        report = Executor(builtin_handlers()).run(self._chain())
        self.assertIsNone(report.cost)


if __name__ == "__main__":
    unittest.main()
