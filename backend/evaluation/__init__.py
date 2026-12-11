"""Evaluation dataset and metrics harness for ORBIT AI."""

from backend.evaluation.dataset import ORBIT_EVAL_CORPUS, build_evaluation_dataset
from backend.evaluation.runner import EvalCaseOutcome, EvaluationReport, OrbitEvaluationHarness

__all__ = [
    "ORBIT_EVAL_CORPUS",
    "build_evaluation_dataset",
    "EvalCaseOutcome",
    "EvaluationReport",
    "OrbitEvaluationHarness",
]
