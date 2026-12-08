import unittest

import _bootstrap  # noqa: F401
from agent_framework_pro import (
    DAG, CycleError, DuplicateNodeError, Node, RulePlanner, UnknownNodeError,
)


class TestDAGConstruction(unittest.TestCase):
    def test_add_and_query_nodes(self):
        dag = DAG()
        dag.add_node(Node(id="a"))
        dag.add_node(Node(id="b", dependencies=("a",)))
        self.assertEqual(len(dag), 2)
        self.assertIn("a", dag)
        self.assertEqual(dag.node_ids(), ["a", "b"])
        self.assertEqual(dag.dependents("a"), ["b"])
        self.assertEqual(dag.descendants("a"), {"b"})

    def test_duplicate_node_rejected(self):
        dag = DAG()
        dag.add_node(Node(id="a"))
        with self.assertRaises(DuplicateNodeError):
            dag.add_node(Node(id="a"))

    def test_unknown_dependency_rejected(self):
        dag = DAG()
        with self.assertRaises(UnknownNodeError):
            dag.add_node(Node(id="b", dependencies=("missing",)))

    def test_self_dependency_is_a_cycle(self):
        with self.assertRaises(CycleError):
            Node(id="a", dependencies=("a",))

    def test_add_dependency_cycle_detected_and_rolled_back(self):
        dag = DAG()
        dag.add_node(Node(id="a"))
        dag.add_node(Node(id="b", dependencies=("a",)))
        dag.add_node(Node(id="c", dependencies=("b",)))
        with self.assertRaises(CycleError) as ctx:
            dag.add_dependency("a", "c")
        # The reported cycle must mention the loop members.
        self.assertTrue({"a", "b", "c"} <= set(ctx.exception.cycle))
        # Rollback: 'a' still has no dependencies and DAG stays usable.
        self.assertEqual(dag.get("a").dependencies, ())
        self.assertEqual(dag.topological_order(), ["a", "b", "c"])

    def test_add_dependency_unknown_node(self):
        dag = DAG()
        dag.add_node(Node(id="a"))
        with self.assertRaises(UnknownNodeError):
            dag.add_dependency("a", "ghost")
        with self.assertRaises(UnknownNodeError):
            dag.add_dependency("ghost", "a")

    def test_dynamic_node_insertion(self):
        dag = DAG()
        dag.add_node(Node(id="a"))
        self.assertEqual(dag.topological_layers(), [["a"]])
        dag.add_node(Node(id="b", dependencies=("a",)))
        dag.add_node(Node(id="c", dependencies=("a",)))
        self.assertEqual(dag.topological_layers(), [["a"], ["b", "c"]])


class TestTopologicalOrder(unittest.TestCase):
    def test_dependencies_come_first(self):
        dag = DAG()
        dag.add_node(Node(id="root"))
        dag.add_node(Node(id="left", dependencies=("root",)))
        dag.add_node(Node(id="right", dependencies=("root",)))
        dag.add_node(Node(id="join", dependencies=("left", "right")))
        order = dag.topological_order()
        pos = {nid: i for i, nid in enumerate(order)}
        self.assertLess(pos["root"], pos["left"])
        self.assertLess(pos["root"], pos["right"])
        self.assertLess(pos["left"], pos["join"])
        self.assertLess(pos["right"], pos["join"])

    def test_layers_are_sorted_and_deterministic(self):
        dag = DAG()
        for nid in ["z", "m", "a"]:
            dag.add_node(Node(id=nid))
        dag.add_node(Node(id="end", dependencies=("z", "m", "a")))
        self.assertEqual(dag.topological_layers(), [["a", "m", "z"], ["end"]])
        # Repeated calls are identical.
        self.assertEqual(dag.topological_layers(), dag.topological_layers())

    def test_ready_nodes(self):
        dag = DAG()
        dag.add_node(Node(id="a"))
        dag.add_node(Node(id="b", dependencies=("a",)))
        dag.add_node(Node(id="c"))
        self.assertEqual(dag.ready_nodes([]), ["a", "c"])
        self.assertEqual(dag.ready_nodes(["a"]), ["b", "c"])
        self.assertEqual(dag.ready_nodes(["a", "b", "c"]), [])


class TestRulePlanner(unittest.TestCase):
    def setUp(self):
        self.planner = RulePlanner()

    def test_semicolon_steps_form_a_chain(self):
        dag = self.planner.plan("collect data; clean data; summarise")
        self.assertEqual(dag.node_ids(), ["step-1", "step-2", "step-3"])
        self.assertEqual(dag.get("step-2").dependencies, ("step-1",))
        self.assertEqual(dag.get("step-3").payload["text"], "summarise")

    def test_report_template_has_parallel_branch(self):
        dag = self.planner.plan("write a market report")
        layers = dag.topological_layers()
        self.assertEqual(layers[0], ["gather"])
        self.assertEqual(layers[1], ["analyse", "verify"])
        self.assertEqual(layers[2], ["write"])

    def test_single_task_fallback(self):
        dag = self.planner.plan("say hello")
        self.assertEqual(dag.node_ids(), ["task"])

    def test_empty_task_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.plan("   ")

    def test_plan_steps_explicit(self):
        dag = self.planner.plan_steps([
            {"id": "a", "handler": "echo", "payload": {"text": "hi"}},
            {"id": "b", "handler": "upper", "depends_on": ["a"], "retries": 2},
        ])
        self.assertEqual(dag.get("b").retries, 2)
        self.assertEqual(dag.topological_order(), ["a", "b"])

    def test_planner_is_deterministic(self):
        one = self.planner.plan("write a report")
        two = self.planner.plan("write a report")
        self.assertEqual(one.topological_layers(), two.topological_layers())
        self.assertEqual([n.payload for n in one.nodes()],
                         [n.payload for n in two.nodes()])


if __name__ == "__main__":
    unittest.main()
