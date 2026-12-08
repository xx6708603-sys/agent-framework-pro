import random
import unittest

import _bootstrap  # noqa: F401
from agent_framework_pro import DAG, Executor, Node, builtin_handlers


def diamond_dag() -> DAG:
    dag = DAG()
    dag.add_node(Node(id="root", handler="echo", payload={"text": "base"}))
    dag.add_node(Node(id="left", handler="upper", dependencies=("root",)))
    dag.add_node(Node(id="right", handler="echo", dependencies=("root",),
                      payload={"text": "side"}))
    dag.add_node(Node(id="join", handler="join", dependencies=("left", "right")))
    return dag


class TestSchedulingOrder(unittest.TestCase):
    def test_dependencies_complete_before_dependents_start(self):
        order = []

        def recording(node, deps):
            order.append(node.id)
            return node.id

        executor = Executor({"rec": recording})
        dag = DAG()
        dag.add_node(Node(id="a", handler="rec"))
        dag.add_node(Node(id="b", handler="rec", dependencies=("a",)))
        dag.add_node(Node(id="c", handler="rec", dependencies=("a",)))
        dag.add_node(Node(id="d", handler="rec", dependencies=("b", "c")))
        report = executor.run(dag)
        self.assertEqual(report.succeeded, ["a", "b", "c", "d"])
        pos = {nid: i for i, nid in enumerate(order)}
        self.assertLess(pos["a"], pos["b"])
        self.assertLess(pos["a"], pos["c"])
        self.assertLess(pos["b"], pos["d"])
        self.assertLess(pos["c"], pos["d"])

    def test_diamond_outputs(self):
        report = Executor(builtin_handlers()).run(diamond_dag())
        self.assertEqual(report.results["left"].output, "BASE")
        self.assertEqual(report.results["join"].output, "BASE | side")
        self.assertEqual(report.layers, [["root"], ["left", "right"], ["join"]])


class TestParallelDeterminism(unittest.TestCase):
    def test_simulated_parallel_merge_is_deterministic(self):
        outputs = []
        for _ in range(5):
            report = Executor(builtin_handlers()).run(diamond_dag())
            outputs.append(report.as_comparable())
        for other in outputs[1:]:
            self.assertEqual(outputs[0], other)

    def test_thread_mode_merge_is_deterministic(self):
        dag = DAG()
        for i in range(8):
            dag.add_node(Node(id=f"w{i}", handler="echo", payload={"text": f"v{i}"}))
        dag.add_node(Node(id="all", handler="join",
                          dependencies=tuple(f"w{i}" for i in range(8))))
        results = []
        for _ in range(3):
            report = Executor(builtin_handlers(), mode="thread").run(dag)
            results.append(report.as_comparable())
        for other in results[1:]:
            self.assertEqual(results[0], other)
        self.assertEqual(results[0]["all"]["output"],
                         " | ".join(f"v{i}" for i in range(8)))


class TestFailurePolicies(unittest.TestCase):
    def _handlers(self):
        def boom(node, deps):
            raise RuntimeError("kaboom")

        handlers = builtin_handlers()
        handlers["boom"] = boom
        return handlers

    def _dag(self):
        dag = DAG()
        dag.add_node(Node(id="ok", handler="echo", payload={"text": "fine"}))
        dag.add_node(Node(id="bad", handler="boom"))
        dag.add_node(Node(id="child", handler="echo", dependencies=("bad",),
                          payload={"text": "never"}))
        dag.add_node(Node(id="grandchild", handler="echo",
                          dependencies=("child",), payload={"text": "never2"}))
        dag.add_node(Node(id="independent", handler="echo",
                          dependencies=("ok",), payload={"text": "runs"}))
        return dag

    def test_skip_policy_skips_only_dependents(self):
        report = Executor(self._handlers(), failure_policy="skip").run(self._dag())
        self.assertEqual(report.results["bad"].status, "failed")
        self.assertEqual(report.results["child"].status, "skipped")
        self.assertEqual(report.results["grandchild"].status, "skipped")
        self.assertEqual(report.results["ok"].status, "success")
        self.assertEqual(report.results["independent"].status, "success")

    def test_fail_fast_cancels_remaining_work(self):
        dag = DAG()
        dag.add_node(Node(id="bad", handler="boom"))
        dag.add_node(Node(id="later", handler="echo", payload={"text": "x"}))
        dag.add_node(Node(id="after", handler="echo", dependencies=("later",),
                          payload={"text": "y"}))
        report = Executor(self._handlers(), failure_policy="fail_fast").run(dag)
        self.assertEqual(report.results["bad"].status, "failed")
        # 'later' shares layer 0 with 'bad' and may finish; 'after' must not run.
        self.assertEqual(report.results["after"].status, "cancelled")

    def test_exception_isolation_between_siblings(self):
        report = Executor(self._handlers(), failure_policy="skip").run(self._dag())
        # The exploding node did not corrupt its sibling's output.
        self.assertEqual(report.results["ok"].output, "fine")
        self.assertIn("kaboom", report.results["bad"].error)

    def test_unknown_handler_fails_only_that_node(self):
        dag = DAG()
        dag.add_node(Node(id="mystery", handler="does-not-exist"))
        dag.add_node(Node(id="fine", handler="echo", payload={"text": "ok"}))
        report = Executor(builtin_handlers()).run(dag)
        self.assertEqual(report.results["mystery"].status, "failed")
        self.assertIn("unknown handler", report.results["mystery"].error)
        self.assertEqual(report.results["fine"].status, "success")


class TestRetries(unittest.TestCase):
    def test_retry_until_success(self):
        calls = {"n": 0}

        def flaky(node, deps):
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return "recovered"

        dag = DAG()
        dag.add_node(Node(id="flaky", handler="flaky", retries=2))
        report = Executor({"flaky": flaky}).run(dag)
        self.assertEqual(report.results["flaky"].status, "success")
        self.assertEqual(report.results["flaky"].output, "recovered")
        self.assertEqual(report.results["flaky"].attempts, 3)

    def test_retry_exhaustion_fails(self):
        def always(node, deps):
            raise RuntimeError("permanent")

        dag = DAG()
        dag.add_node(Node(id="n", handler="always", retries=1))
        report = Executor({"always": always}).run(dag)
        self.assertEqual(report.results["n"].status, "failed")
        self.assertEqual(report.results["n"].attempts, 2)


class TestDynamicNodes(unittest.TestCase):
    def test_handler_can_add_nodes_mid_run(self):
        def spawner(node, deps):
            return {"__add_nodes__": [
                Node(id="spawned", handler="echo", dependencies=("spawner",),
                     payload={"text": "child output"}),
            ]}

        dag = DAG()
        dag.add_node(Node(id="spawner", handler="spawner"))
        report = Executor({"spawner": spawner, **builtin_handlers()}).run(dag)
        self.assertEqual(report.results["spawned"].status, "success")
        self.assertEqual(report.results["spawned"].output, "child output")

    def test_callback_can_add_nodes(self):
        dag = DAG()
        dag.add_node(Node(id="first", handler="echo", payload={"text": "1"}))

        def on_complete(result, current_dag):
            if result.node_id == "first" and "second" not in current_dag:
                current_dag.add_node(Node(
                    id="second", handler="echo", dependencies=("first",),
                    payload={"text": "2"}))

        report = Executor(builtin_handlers()).run(dag, on_node_complete=on_complete)
        self.assertEqual(report.succeeded, ["first", "second"])


class TestRandomDagAgainstReference(unittest.TestCase):
    """Random DAGs: executor output must equal a plain topological
    reference implementation computed independently in the test."""

    @staticmethod
    def _reference(dag, values):
        outputs = {}
        for nid in dag.topological_order():
            node = dag.get(nid)
            outputs[nid] = values[nid] + sum(outputs[d] for d in node.dependencies)
        return outputs

    def test_random_dags_match_reference(self):
        for seed in range(25):
            rng = random.Random(seed)
            n = rng.randint(2, 14)
            dag = DAG()
            values = {}
            for i in range(n):
                nid = f"n{i:02d}"
                deps = tuple(f"n{j:02d}" for j in range(i) if rng.random() < 0.35)
                values[nid] = rng.randint(-5, 9)
                dag.add_node(Node(id=nid, handler="acc", dependencies=deps,
                                  payload={"value": values[nid]}))
            handlers = {
                "acc": lambda node, deps: node.payload["value"] + sum(deps.values())
            }
            report = Executor(handlers).run(dag)
            expected = self._reference(dag, values)
            self.assertEqual(report.outputs, expected, f"seed={seed}")
            self.assertEqual(report.failed, [], f"seed={seed}")


if __name__ == "__main__":
    unittest.main()
