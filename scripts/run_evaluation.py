"""CLI script to run ORBIT AI's 35-request Phase 12 evaluation benchmark."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.evaluation import OrbitEvaluationHarness  # noqa: E402


def main() -> None:
    harness = OrbitEvaluationHarness()
    report = harness.run_suite()
    summary = report.model_dump(exclude={"outcomes"})
    print("=== ORBIT AI Evaluation Scorecard ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
