import math
import unittest

import _bootstrap  # noqa: F401
from agent_framework_pro import (
    EpisodicMemory, MemorySystem, SemanticMemory, WorkingMemory,
    cosine_similarity, embed_text,
)


class TestWorkingMemory(unittest.TestCase):
    def test_put_get_snapshot(self):
        mem = WorkingMemory(capacity=8)
        mem.put("goal", "ship it")
        mem.put("step", 3)
        self.assertEqual(mem.get("goal"), "ship it")
        self.assertEqual(mem.get("missing", "fallback"), "fallback")
        self.assertEqual(mem.snapshot(), {"goal": "ship it", "step": 3})

    def test_overwrite_keeps_single_entry(self):
        mem = WorkingMemory(capacity=8)
        mem.put("k", 1)
        mem.put("k", 2)
        self.assertEqual(len(mem), 1)
        self.assertEqual(mem.get("k"), 2)

    def test_compression_bounds_size_and_keeps_recent(self):
        mem = WorkingMemory(capacity=4)
        for i in range(10):
            mem.put(f"k{i}", i)
        self.assertLessEqual(len(mem), 4)
        self.assertGreaterEqual(mem.compression_count, 1)
        # Most recent entries survive verbatim.
        self.assertEqual(mem.get("k9"), 9)
        self.assertEqual(mem.get("k8"), 8)
        # Older keys are folded into the summary, not silently lost.
        summary = mem.get(WorkingMemory.SUMMARY_KEY)
        self.assertIsNotNone(summary)
        self.assertIn("k0", summary["folded_keys"])

    def test_manual_compress(self):
        mem = WorkingMemory(capacity=16)
        for i in range(6):
            mem.put(f"k{i}", i)
        mem.compress()
        self.assertEqual(mem.compression_count, 1)
        self.assertEqual(len(mem), 4)  # 3 folded -> summary + 3 remaining

    def test_reserved_key_rejected(self):
        mem = WorkingMemory()
        with self.assertRaises(ValueError):
            mem.put(WorkingMemory.SUMMARY_KEY, {})

    def test_capacity_floor(self):
        with self.assertRaises(ValueError):
            WorkingMemory(capacity=1)


class TestEpisodicMemory(unittest.TestCase):
    def setUp(self):
        self.mem = EpisodicMemory()
        self.mem.record("task-1", [{"node": "gather", "output": "raw data"}],
                        outcome="success", recorded_at=1.0)
        self.mem.record("task-2", [{"node": "write", "output": "draft report"}],
                        outcome="success", recorded_at=2.0)
        self.mem.record("task-1", [{"node": "verify", "output": "checked"}],
                        outcome="retry success", recorded_at=3.0)

    def test_retrieve_by_task(self):
        hits = self.mem.retrieve_by_task("task-1")
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].steps[0]["node"], "gather")

    def test_retrieve_by_keyword(self):
        hits = self.mem.retrieve_by_keyword("report")
        self.assertEqual([h.task_id for h in hits], ["task-2"])

    def test_unknown_task_returns_empty(self):
        self.assertEqual(self.mem.retrieve_by_task("nope"), [])
        self.assertEqual(len(self.mem), 3)


class TestSemanticMemory(unittest.TestCase):
    def test_identical_text_scores_one(self):
        mem = SemanticMemory()
        mem.put("cats", "cats are small mammals")
        results = mem.search("cats are small mammals")
        self.assertEqual(results[0][0], "cats")
        self.assertAlmostEqual(results[0][1], 1.0, places=9)

    def test_relevant_entry_ranks_first(self):
        mem = SemanticMemory()
        mem.put("python", "python programming language code")
        mem.put("cooking", "cooking recipes kitchen food")
        mem.put("gardening", "gardening plants soil water")
        results = mem.search("python code programming")
        self.assertEqual(results[0][0], "python")
        self.assertGreater(results[0][1], results[1][1])

    def test_explicit_vectors_cosine_ordering(self):
        mem = SemanticMemory(dim=2)
        mem.put_vector("east", [1.0, 0.0])
        mem.put_vector("north", [0.0, 1.0])
        mem.put_vector("northeast", [1.0, 1.0])
        results = mem.search_vector([1.0, 0.0], top_k=3)
        self.assertEqual([k for k, _ in results], ["east", "northeast", "north"])
        self.assertAlmostEqual(results[0][1], 1.0)
        self.assertAlmostEqual(results[1][1], 1 / math.sqrt(2))
        self.assertAlmostEqual(results[2][1], 0.0)

    def test_ties_broken_by_key_for_determinism(self):
        mem = SemanticMemory(dim=2)
        mem.put_vector("b-key", [1.0, 0.0])
        mem.put_vector("a-key", [1.0, 0.0])
        results = mem.search_vector([1.0, 0.0], top_k=2)
        self.assertEqual([k for k, _ in results], ["a-key", "b-key"])

    def test_get_remove_and_dimension_guard(self):
        mem = SemanticMemory(dim=4)
        mem.put("k", "some fact")
        self.assertEqual(mem.get("k"), "some fact")
        self.assertTrue(mem.remove("k"))
        self.assertFalse(mem.remove("k"))
        self.assertIsNone(mem.get("k"))
        with self.assertRaises(ValueError):
            mem.put_vector("bad", [1.0, 2.0])

    def test_embedding_is_deterministic(self):
        self.assertEqual(embed_text("hello world"), embed_text("hello world"))
        self.assertAlmostEqual(
            cosine_similarity(embed_text("a b"), embed_text("a b")), 1.0)


class TestMemorySystemBundle(unittest.TestCase):
    def test_three_tiers_cooperate(self):
        system = MemorySystem()
        system.working.put("goal", "demo")
        system.episodic.record("t1", [{"node": "a", "output": "x"}])
        system.semantic.put("fact", "the demo worked")
        self.assertEqual(system.working.get("goal"), "demo")
        self.assertEqual(len(system.episodic.retrieve_by_task("t1")), 1)
        self.assertEqual(system.semantic.search("demo worked")[0][0], "fact")


if __name__ == "__main__":
    unittest.main()
