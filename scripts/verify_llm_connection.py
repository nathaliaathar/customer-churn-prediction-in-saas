# Title: Optional check of the separate LLM adapter (not used by the deployed app)
# Explanation: Requires requirements-llm.txt and a .env key; never logs credentials.

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR / "notebooks") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "notebooks"))

from src.copilot.agent import RevenueIQAgent  # noqa: E402
from src.copilot.optional_llm import (  # noqa: E402
    get_llm_settings,
    sanitize_error_message,
    verify_llm_connection,
)
from src.copilot.store import get_store  # noqa: E402


def run_live_verification() -> dict[str, Any]:
    # Title: Execute end-to-end LLM connectivity and analytical tool-calling checks
    # Explanation: Report non-sensitive configuration, connection status, and multi-turn query outcomes.
    env_file = PROJECT_DIR / ".env"
    settings = get_llm_settings()
    conn = verify_llm_connection(settings, use_cache=False)

    report: dict[str, Any] = {
        "dotenv_file_exists": env_file.exists(),
        "api_key_configured": settings.is_configured,
        "model": settings.model,
        "base_url": settings.base_url,
        "is_gemini_target": settings.is_gemini,
        "connection_succeeded": conn.connected,
        "status_indicator": conn.status_label,
        "connection_detail": sanitize_error_message(conn.detail, settings.api_key),
        "queries": [],
    }

    store = get_store()
    agent = RevenueIQAgent(store=store, llm_settings=settings)

    test_turns = [
        ("single_tool_function_calling", "How much revenue is currently at risk across active customers?"),
        (
            "multi_step_customer_analysis",
            "Why is customer 43640 likely to churn, and should we prioritize this customer for a retention offer?",
        ),
        ("contextual_budget_turn_1", "How should we allocate a $10,000 retention budget?"),
        ("contextual_followup_turn_2", "What happens if intervention effectiveness decreases by 20%?"),
    ]

    for label, prompt in test_turns:
        res = agent.ask(prompt)
        report["queries"].append(
            {
                "test": label,
                "question": prompt,
                "execution_mode": res.audit.mode,
                "model_used": res.audit.model_name,
                "tools_called": [t["tool"] for t in res.audit.tools_used],
                "customers_analyzed": res.audit.customers_analyzed,
                "kpis_returned": [f"{k.label}: {k.value}" for k in res.kpis],
                "executive_recommendation_preview": (res.executive_recommendation or "")[:180],
            }
        )

    report["active_mode_after_queries"] = agent.active_mode_label
    return report


if __name__ == "__main__":
    summary = run_live_verification()
    print(json.dumps(summary, indent=2))
