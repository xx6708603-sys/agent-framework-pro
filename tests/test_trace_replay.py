import unittest

import _bootstrap  # noqa: F401
from agent_framework_pro import (
    DAG, Executor, Node, TraceRecorder, builtin_handlers, replay_trace,
)


def mixed_dag() -> DAG:
    dag = DAG()
    dag.add_node(Node(id="root", handler="echo", payload={"text": "seed"}))
    dag.add_node(Node(id="good", handler="upper", dependencies=("root",)))
    dag.add_node(Node(id="bad", handler="boom", dependencies=("root",)))
    dag.add_node(Node(id="orphan", handler="echo", dependencies=("bad",),
                      payload={"text": "never runs"}))
    dag.add_node(Node(id="final", handler="join", dependencies=("good",)))
    return dag


class TestTraceRecording(unittest.TestCase):
    def test_every_attempt_is_recorded_in_order(self):
        handlers = builtin_handlers()
        handlers["boom"] = lambda node, deps: (_ for _ in ()).throw(RuntimeError("x"))
        dag = DAG()
        dag.add_node(Node(id="flaky", handler="boom", retries=1))
        report = Executor(handlers).run(dag)
        events = report.trace.events_for("flaky")
        self.assertEqual([e.event for e in events],
                         ["start", "retry", "start", "failure"])
        seqs = [e.seq for e in report.trace.events]
        self.assertEqual(seqs, sorted(seqs))

    def test_trace_round_trips_through_json(self):
        report = Executor(builtin_handlers()).run(mixed_dag_no_boom())
        restored = TraceRecorder.from_json(report.trace.to_json())
        self.assertEqual([e.to_dict() for e in restored.events],
                         [e.to_dict() for e in report.trace.events])

    def test_recorded_output_is_isolated_from_later_mutation(self):
        shared = {"items": [1]}

        def handler(node, deps):
            return shared

        dag = DAG()
        dag.add_node(Node(id="n", handler="h"))
        report = Executor({"h": handler}).run(dag)
        shared["items"].append(99)
        recorded = [e for e in report.trace.events if e.event == "success"][0]
        self.assertEqual(recorded.output, {"items": [1]})


def mixed_dag_no_boom() -> DAG:
    dag = DAG()
    dag.add_node(Node(id="root", handler="echo", payload={"text": "seed"}))
    dag.add_node(Node(id="good", handler="upper", dependencies=("root",)))
    return dag


class TestReplayConsistency(unittest.TestCase):
    def test_replay_matches_original_item_by_item(self):
        handlers = builtin_handlers()
        handlers["boom"] = lambda node, deps: (_ for _ in ()).throw(RuntimeError("x"))
        report = Executor(handlers, failure_policy="skip").run(mixed_dag())
        replay = replay_trace(report.trace)
        self.assertTrue(replay.matches(report.as_comparable()))
        for nid, result in report.results.items():
            self.assertEqual(replay.status_of(nid), result.status, nid)
            self.assertEqual(replay.output_of(nid), result.output, nid)

    def test_replay_never_reruns_handlers(self):
        calls = {"n": 0}

        def counting(node, deps):
            calls["n"] += 1
            return f"ran-{node.id}"

        dag = DAG()
        dag.add_node(Node(id="a", handler="counting"))
        dag.add_node(Node(id="b", handler="counting", dependencies=("a",)))
        report = Executor({"counting": counting}).run(dag)
        self.assertEqual(calls["n"], 2)
        replay = replay_trace(report.trace)
        replay_trace(report.trace)  # replay twice for good measure
        self.assertEqual(calls["n"], 2)
        self.assertEqual(replay.output_of("b"), "ran-b")

    def test_replay_detects_tampered_original(self):
        report = Executor(builtin_handlers()).run(mixed_dag_no_boom())
        replay = replay_trace(report.trace)
        tampered = report.as_comparable()
        tampered["good"]["output"] = "DIFFERENT"
        self.assertFalse(replay.matches(tampered))

    def test_replay_of_restored_trace_still_matches(self):
        report = Executor(builtin_handlers()).run(mixed_dag_no_boom())
        restored = TraceRecorder.from_json(report.trace.to_json())
        self.assertTrue(replay_trace(restored).matches(report.as_comparable()))

    def test_two_runs_produce_identical_traces(self):
        traces = []
        for _ in range(2):
            report = Executor(builtin_handlers()).run(mixed_dag_no_boom())
            traces.append(report.trace.to_json())
        self.assertEqual(traces[0], traces[1])


if __name__ == "__main__":
    unittest.main()
