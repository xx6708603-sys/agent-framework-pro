import unittest

import _bootstrap  # noqa: F401
from agent_framework_pro import EvalCase, Evaluator


class TestExactScorer(unittest.TestCase):
    def setUp(self):
        self.ev = Evaluator()

    def test_exact_pass_and_fail(self):
        case = EvalCase(id="c1", input="q", expected="answer")
        self.assertTrue(self.ev.score_case(case, "answer").passed)
        result = self.ev.score_case(case, "Answer")
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.0)

    def test_exact_structured_values(self):
        case = EvalCase(id="c2", input=None, expected={"a": [1, 2]})
        self.assertTrue(self.ev.score_case(case, {"a": [1, 2]}).passed)
        self.assertFalse(self.ev.score_case(case, {"a": [2, 1]}).passed)


class TestRegexScorer(unittest.TestCase):
    def test_regex_search_semantics(self):
        case = EvalCase(id="r1", input=None, expected=r"order #\d+ confirmed",
                        scorer="regex")
        ev = Evaluator()
        self.assertTrue(ev.score_case(case, "Your order #4821 confirmed.").passed)
        self.assertFalse(ev.score_case(case, "order pending").passed)

    def test_regex_pattern_param_overrides_expected(self):
        case = EvalCase(id="r2", input=None, expected="ignored", scorer="regex",
                        scorer_params={"pattern": r"^ok$"})
        self.assertTrue(Evaluator().score_case(case, "ok").passed)


class TestJsonStructureScorer(unittest.TestCase):
    def setUp(self):
        self.ev = Evaluator()
        self.case = EvalCase(
            id="j1", input=None, scorer="json_structure",
            expected={"name": "str", "age": "int",
                      "tags": ["str"], "meta": {"active": "bool"}})

    def test_matching_structure_passes(self):
        actual = {"name": "Ada", "age": 36, "tags": ["a", "b"],
                  "meta": {"active": True}, "extra": "allowed"}
        self.assertTrue(self.ev.score_case(self.case, actual).passed)

    def test_missing_key_fails_with_path(self):
        actual = {"name": "Ada", "tags": [], "meta": {"active": True}}
        result = self.ev.score_case(self.case, actual)
        self.assertFalse(result.passed)
        self.assertIn("$.age", result.detail)

    def test_wrong_leaf_type_fails_with_path(self):
        actual = {"name": "Ada", "age": "36", "tags": [], "meta": {"active": True}}
        result = self.ev.score_case(self.case, actual)
        self.assertFalse(result.passed)
        self.assertIn("$.age", result.detail)

    def test_bool_is_not_int_in_structure(self):
        actual = {"name": "Ada", "age": True, "tags": [], "meta": {"active": True}}
        self.assertFalse(self.ev.score_case(self.case, actual).passed)

    def test_list_element_type_checked(self):
        actual = {"name": "Ada", "age": 36, "tags": ["ok", 7],
                  "meta": {"active": True}}
        result = self.ev.score_case(self.case, actual)
        self.assertFalse(result.passed)
        self.assertIn("$.tags[1]", result.detail)


class TestNumericToleranceScorer(unittest.TestCase):
    def setUp(self):
        self.ev = Evaluator()

    def test_absolute_tolerance_boundary(self):
        case = EvalCase(id="n1", input=None, expected=10.0,
                        scorer="numeric_tolerance",
                        scorer_params={"tolerance": 0.5})
        self.assertTrue(self.ev.score_case(case, 10.5).passed)   # exactly at limit
        self.assertTrue(self.ev.score_case(case, 9.6).passed)
        self.assertFalse(self.ev.score_case(case, 10.51).passed)

    def test_relative_tolerance(self):
        case = EvalCase(id="n2", input=None, expected=200.0,
                        scorer="numeric_tolerance",
                        scorer_params={"tolerance": 0.05, "relative": True})
        self.assertTrue(self.ev.score_case(case, 209.0).passed)
        self.assertFalse(self.ev.score_case(case, 211.0).passed)

    def test_non_numeric_fails_cleanly(self):
        case = EvalCase(id="n3", input=None, expected=1.0,
                        scorer="numeric_tolerance")
        result = self.ev.score_case(case, "soon")
        self.assertFalse(result.passed)
        self.assertIn("non-numeric", result.detail)


class TestAggregateReport(unittest.TestCase):
    def setUp(self):
        self.cases = [
            EvalCase(id="a", input=1, expected=2, category="math"),
            EvalCase(id="b", input=2, expected=4, category="math"),
            EvalCase(id="c", input="x", expected=r"^x+$", scorer="regex",
                     category="text"),
            EvalCase(id="d", input=3, expected=9, category="math"),
        ]

    def test_pass_rate_and_breakdowns(self):
        report = Evaluator().evaluate(self.cases, {"a": 2, "b": 5, "c": "xxx", "d": 9})
        self.assertEqual(report.total, 4)
        self.assertEqual(report.passed, 3)
        self.assertAlmostEqual(report.pass_rate, 0.75)
        self.assertEqual(report.by_category["math"]["passed"], 2.0)
        self.assertAlmostEqual(report.by_category["math"]["pass_rate"], 2 / 3)
        self.assertEqual(report.by_category["text"]["pass_rate"], 1.0)
        self.assertEqual(report.by_scorer["regex"]["passed"], 1.0)
        self.assertEqual(report.by_scorer["exact"]["total"], 3.0)

    def test_missing_output_fails_that_case(self):
        report = Evaluator().evaluate(self.cases, {"a": 2})
        self.assertEqual(report.passed, 1)
        missing = [r for r in report.results if r.detail == "missing output"]
        self.assertEqual(len(missing), 3)

    def test_evaluate_callable_isolates_crashes(self):
        def system(value):
            if value == 2:
                raise RuntimeError("model exploded")
            return value * value if isinstance(value, int) else value * 3

        report = Evaluator().evaluate_callable(self.cases, system)
        by_id = {r.case_id: r for r in report.results}
        self.assertFalse(by_id["b"].passed)
        self.assertIn("system raised", by_id["b"].detail)
        self.assertTrue(by_id["d"].passed)
        self.assertTrue(by_id["c"].passed)

    def test_unknown_scorer_rejected(self):
        case = EvalCase(id="z", input=None, expected=1, scorer="vibes")
        with self.assertRaises(ValueError):
            Evaluator().score_case(case, 1)

    def test_empty_report(self):
        report = Evaluator().evaluate([], {})
        self.assertEqual(report.pass_rate, 0.0)
        self.assertEqual(report.mean_score, 0.0)


if __name__ == "__main__":
    unittest.main()
