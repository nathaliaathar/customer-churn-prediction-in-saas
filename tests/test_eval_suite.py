# Title: Execute 34-question AI evaluation benchmark inside pytest
# Explanation: Assert 100% pass rate on tool selection, structure, context, and numerical grounding.

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
for p in (PROJECT_DIR, PROJECT_DIR / "notebooks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.evaluate_copilot import run_evaluation  # noqa: E402


def test_thirty_plus_representative_business_questions_benchmark():
    # Title: Run full evaluation suite and require at least 30 passing business queries
    # Explanation: Validate tool-calling accuracy and deterministic metrics across 34 benchmark cases.
    summary = run_evaluation(write_report=False)
    assert summary["total_questions"] >= 30
    failures = [r for r in summary["results"] if not r["passed"]]
    assert summary["failed"] == 0, f"Evaluation failures: {failures}"
