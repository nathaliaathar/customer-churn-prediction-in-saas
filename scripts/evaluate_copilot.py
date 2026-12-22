# Title: Run the Intelligent Analytics Copilot evaluation benchmark
# Explanation: Verify tool selection, 5-part executive structure, and exact numerical grounding.

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "notebooks"))

from src.copilot.agent import RevenueIQAgent  # noqa: E402
from src.copilot.config import EVALUATION_DIR  # noqa: E402
from src.copilot.store import get_store  # noqa: E402

REQUIRED_SECTIONS = (
    "### 1. Direct Answer",
    "### 2. Supporting Data",
    "### 3. Business & Financial Implications",
    "### 4. Recommended Actions",
    "### 5. Assumptions & Limitations",
)


def run_evaluation(questions_path: Path | None = None, write_report: bool = True) -> dict[str, Any]:
    # Title: Execute evaluation benchmark and record pass/fail assertions
    # Explanation: Test every question against expected tools, customer counts, and grounded substrings.
    q_path = questions_path or (EVALUATION_DIR / "copilot_eval_questions.json")
    cases = json.loads(q_path.read_text())
    store = get_store()
    agent = RevenueIQAgent(store=store)

    results = []
    started = time.perf_counter()

    for case in cases:
        if case.get("reset_context", True):
            agent.reset_context()

        t0 = time.perf_counter()
        response = agent.ask(case["question"])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        actual_tools = [t["tool"] for t in response.audit.tools_used]
        expected_tools = case["expected_tools"]
        tools_match = all(req_tool in actual_tools for req_tool in expected_tools) and (
            len(actual_tools) == 0 if len(expected_tools) == 0 else True
        )
        mode_match = response.audit.mode == case["expected_mode"]
        count_match = response.audit.customers_analyzed == case["expected_customers_analyzed"]
        sections_present = all(sec in response.answer_markdown for sec in REQUIRED_SECTIONS)
        missing_substrings = [
            s for s in case["expected_substrings"] if s.lower() not in response.answer_markdown.lower()
        ]
        passed = bool(tools_match and mode_match and count_match and sections_present and not missing_substrings)

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "passed": passed,
                "latency_ms": latency_ms,
                "expected_mode": case["expected_mode"],
                "actual_mode": response.audit.mode,
                "expected_tools": expected_tools,
                "actual_tools": actual_tools,
                "expected_customers_analyzed": case["expected_customers_analyzed"],
                "actual_customers_analyzed": response.audit.customers_analyzed,
                "sections_complete": sections_present,
                "missing_substrings": missing_substrings,
            }
        )

    total_seconds = round(time.perf_counter() - started, 3)
    passed_count = sum(1 for r in results if r["passed"])
    summary = {
        "total_questions": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "pass_rate": round(passed_count / len(results), 4) if results else 0.0,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results), 2) if results else 0.0,
        "total_runtime_seconds": total_seconds,
        "results": results,
    }

    if write_report:
        EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
        (EVALUATION_DIR / "copilot_eval_results.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    report = run_evaluation(write_report=True)
    print(
        f"Evaluation complete: {report['passed']}/{report['total_questions']} passed "
        f"({report['pass_rate'] * 100:.1f}%) in {report['total_runtime_seconds']}s "
        f"(avg {report['avg_latency_ms']} ms/query)."
    )
    if report["failed"] > 0:
        for item in report["results"]:
            if not item["passed"]:
                print("FAILED:", item)
        raise SystemExit(1)
