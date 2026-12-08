"""Evaluation integration: cases, rule scorers, aggregate reports.

Scorers are pure functions -- no model judges, no network -- so an
eval run is exactly reproducible:

* ``exact``: strict equality (strings compared verbatim).
* ``regex``: the expected pattern must search-match the actual text.
* ``json_structure``: the actual value must match an expected
  structure template (keys present, leaf types as named).
* ``numeric_tolerance``: ``|actual - expected| <= tolerance``
  (absolute, or relative when ``relative=True``).

Reports aggregate pass rate overall, per category and per scorer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class EvalCase:
    id: str
    input: Any
    expected: Any
    scorer: str = "exact"
    scorer_params: Dict[str, Any] = field(default_factory=dict)
    category: str = "default"


@dataclass
class ScoreResult:
    case_id: str
    scorer: str
    category: str
    passed: bool
    score: float
    detail: str = ""


@dataclass
class EvalReport:
    total: int
    passed: int
    results: List[ScoreResult] = field(default_factory=list)
    by_category: Dict[str, Dict[str, float]] = field(default_factory=dict)
    by_scorer: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total else 0.0

    @property
    def mean_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    def summary(self) -> str:
        return (f"{self.passed}/{self.total} passed "
                f"(pass_rate={self.pass_rate:.3f}, mean_score={self.mean_score:.3f})")


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------

def score_exact(actual: Any, expected: Any, params: Dict[str, Any]) -> ScoreResult:
    passed = actual == expected
    return ScoreResult("", "exact", "", passed, 1.0 if passed else 0.0,
                       "" if passed else f"expected {expected!r}, got {actual!r}")


def score_regex(actual: Any, expected: Any, params: Dict[str, Any]) -> ScoreResult:
    pattern = str(params.get("pattern", expected))
    text = actual if isinstance(actual, str) else str(actual)
    matched = re.search(pattern, text) is not None
    return ScoreResult("", "regex", "", matched, 1.0 if matched else 0.0,
                       "" if matched else f"pattern {pattern!r} not found in {text!r}")


_TYPE_NAMES = {
    "str": str, "string": str, "int": int, "integer": int,
    "float": (int, float), "number": (int, float), "bool": bool,
    "boolean": bool, "list": list, "array": list, "dict": dict,
    "object": dict, "null": type(None), "none": type(None),
}


def _structure_matches(actual: Any, template: Any, path: str) -> Optional[str]:
    """Return None on match, else a human-readable mismatch path."""
    if isinstance(template, str) and template.lower() in _TYPE_NAMES:
        expected_type = _TYPE_NAMES[template.lower()]
        # bool is a subclass of int: keep them distinct.
        if template.lower() in ("int", "integer") and isinstance(actual, bool):
            return f"{path}: expected int, got bool"
        if not isinstance(actual, expected_type):
            return f"{path}: expected {template}, got {type(actual).__name__}"
        return None
    if isinstance(template, dict):
        if not isinstance(actual, dict):
            return f"{path}: expected object, got {type(actual).__name__}"
        for key in sorted(template):
            if key not in actual:
                return f"{path}.{key}: missing"
            problem = _structure_matches(actual[key], template[key], f"{path}.{key}")
            if problem:
                return problem
        return None
    if isinstance(template, list):
        if not isinstance(actual, list):
            return f"{path}: expected array, got {type(actual).__name__}"
        if template:
            for i, item in enumerate(actual):
                problem = _structure_matches(item, template[0], f"{path}[{i}]")
                if problem:
                    return problem
        return None
    # Literal template value: require equality.
    if actual != template:
        return f"{path}: expected {template!r}, got {actual!r}"
    return None


def score_json_structure(actual: Any, expected: Any,
                         params: Dict[str, Any]) -> ScoreResult:
    problem = _structure_matches(actual, expected, "$")
    passed = problem is None
    return ScoreResult("", "json_structure", "", passed,
                       1.0 if passed else 0.0, "" if passed else str(problem))


def score_numeric_tolerance(actual: Any, expected: Any,
                            params: Dict[str, Any]) -> ScoreResult:
    tolerance = float(params.get("tolerance", 1e-9))
    relative = bool(params.get("relative", False))
    try:
        a, e = float(actual), float(expected)
    except (TypeError, ValueError):
        return ScoreResult("", "numeric_tolerance", "", False, 0.0,
                           f"non-numeric value: actual={actual!r} expected={expected!r}")
    diff = abs(a - e)
    limit = tolerance * abs(e) if relative else tolerance
    passed = diff <= limit
    return ScoreResult("", "numeric_tolerance", "", passed,
                       1.0 if passed else 0.0,
                       "" if passed else f"|{a} - {e}| = {diff} > tolerance {limit}")


SCORERS: Dict[str, Callable[[Any, Any, Dict[str, Any]], ScoreResult]] = {
    "exact": score_exact,
    "regex": score_regex,
    "json_structure": score_json_structure,
    "numeric_tolerance": score_numeric_tolerance,
}


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

def _breakdown(results: List[ScoreResult], attr: str) -> Dict[str, Dict[str, float]]:
    buckets: Dict[str, List[ScoreResult]] = {}
    for r in results:
        buckets.setdefault(getattr(r, attr), []).append(r)
    out: Dict[str, Dict[str, float]] = {}
    for key in sorted(buckets):
        items = buckets[key]
        passed = sum(1 for r in items if r.passed)
        out[key] = {
            "total": float(len(items)),
            "passed": float(passed),
            "pass_rate": passed / len(items) if items else 0.0,
        }
    return out


class Evaluator:
    """Runs cases through their scorers and aggregates the report."""

    def __init__(self, scorers: Optional[Dict[str, Callable]] = None) -> None:
        self.scorers = dict(SCORERS)
        if scorers:
            self.scorers.update(scorers)

    def score_case(self, case: EvalCase, actual: Any) -> ScoreResult:
        scorer = self.scorers.get(case.scorer)
        if scorer is None:
            raise ValueError(f"unknown scorer: {case.scorer!r}")
        result = scorer(actual, case.expected, dict(case.scorer_params))
        result.case_id = case.id
        result.scorer = case.scorer
        result.category = case.category
        return result

    def evaluate(self, cases: List[EvalCase],
                 outputs: Dict[str, Any]) -> EvalReport:
        results: List[ScoreResult] = []
        for case in cases:
            if case.id not in outputs:
                results.append(ScoreResult(case.id, case.scorer, case.category,
                                           False, 0.0, "missing output"))
                continue
            results.append(self.score_case(case, outputs[case.id]))
        return self._aggregate(results)

    def evaluate_callable(self, cases: List[EvalCase],
                          fn: Callable[[Any], Any]) -> EvalReport:
        outputs: Dict[str, Any] = {}
        errors: Dict[str, str] = {}
        for case in cases:
            try:
                outputs[case.id] = fn(case.input)
            except Exception as exc:  # a crashing system-under-test fails its case
                errors[case.id] = f"{type(exc).__name__}: {exc}"
        report = self.evaluate(cases, outputs)
        for result in report.results:
            if result.case_id in errors:
                result.detail = f"system raised: {errors[result.case_id]}"
        return report

    @staticmethod
    def _aggregate(results: List[ScoreResult]) -> EvalReport:
        return EvalReport(
            total=len(results),
            passed=sum(1 for r in results if r.passed),
            results=results,
            by_category=_breakdown(results, "category"),
            by_scorer=_breakdown(results, "scorer"),
        )
