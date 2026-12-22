# Title: Test deterministic NLU, follow-up context, scope handling, and offline execution
# Explanation: Verify the default copilot needs no API keys, network access, or LLM libraries.

from __future__ import annotations

import builtins
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.copilot.agent import RevenueIQAgent
from src.copilot.nlu import classify_intent, is_out_of_scope, normalize_question, resolve_follow_up
from src.copilot.store import get_store

PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def store():
    # Title: Provide shared AnalyticsStore
    # Explanation: Load dataset and frozen model once per module.
    return get_store()


def test_synonym_normalization_and_intent_classification():
    # Title: Map business synonyms to planner vocabulary and intents
    # Explanation: Confirm attrition, ARR at stake, VIPs, and spend $X are recognized.
    assert "churn" in normalize_question("What drives attrition?")
    assert "revenue at risk" in normalize_question("How much ARR is at stake?")
    assert "most expensive customers" in normalize_question("Should we email our VIPs?")
    assert "budget of $15k" in normalize_question("If we spend $15k")
    assert normalize_question(normalize_question("a 15k budget")) == normalize_question("a 15k budget")

    assert classify_intent(normalize_question("How much ARR is at stake?")).name == "revenue_risk"
    assert classify_intent(normalize_question("Compare monthly vs annual")).name == "segment_comparison"
    assert classify_intent(normalize_question("How good is the model?")).name == "model_performance"
    assert classify_intent(normalize_question("Why is customer 43640 at risk?")).name == "customer_analysis"


def test_follow_up_resolution_and_scope_detection():
    # Title: Anchor ambiguous follow-ups and flag unrelated questions
    # Explanation: Reuse the previous intent and refuse weather or poetry requests.
    assert resolve_follow_up("what about enterprise?", "revenue_risk").startswith("revenue at risk")
    assert resolve_follow_up("what about enterprise?", None) == "what about enterprise?"
    assert resolve_follow_up("compare monthly vs annual", "revenue_risk") == "compare monthly vs annual"
    assert is_out_of_scope(normalize_question("What's the weather in Paris?"), has_context=False)
    assert not is_out_of_scope(normalize_question("Which plans churn most?"), has_context=False)


def test_contextual_follow_ups_end_to_end(store):
    # Title: Verify multi-turn follow-ups across segments, scenarios, and customers
    # Explanation: Each follow-up inherits filters, assumptions, or the active customer.
    agent = RevenueIQAgent(store=store)
    r1 = agent.ask("How much ARR is at stake?")
    assert [t["tool"] for t in r1.audit.tools_used] == ["get_revenue_at_risk"]
    r2 = agent.ask("what about Enterprise?")
    assert r2.audit.tools_used[0]["tool"] == "get_revenue_at_risk"
    assert r2.audit.tools_used[0]["arguments"]["filters"]["subscription_tier"] == ["Enterprise"]

    agent.ask("If we spend $15k, who should we target?")
    assert agent.context.last_assumptions.budget == 15_000.0
    agent.ask("What if the coupon cost is $35?")
    assert agent.context.last_assumptions.offer_cost == 35.0
    agent.ask("and with 25 percent effectiveness?")
    assert agent.context.last_assumptions.intervention_effectiveness == pytest.approx(0.25)
    assert agent.context.last_assumptions.budget == 15_000.0

    agent.ask("Tell me about account 43640")
    r6 = agent.ask("why are they at risk?")
    assert "CUST-043640" in r6.answer_markdown
    assert "get_customer_churn_drivers" in [t["tool"] for t in r6.audit.tools_used]


def test_unsupported_and_help_questions_are_graceful(store):
    # Title: Handle off-topic and greeting questions without running tools
    # Explanation: Return guidance with suggested questions instead of a forced analysis.
    agent = RevenueIQAgent(store=store)
    off = agent.ask("Write me a poem about cats.")
    assert off.audit.mode == "guardrail_refusal"
    assert off.audit.tools_used == []
    assert "Budget optimization" in off.actions_markdown

    hello = agent.ask("hi")
    assert hello.audit.mode == "deterministic_copilot"
    assert hello.audit.tools_used == []
    assert "Intelligent Analytics Copilot" in hello.executive_recommendation


def test_default_copilot_runs_without_llm_libraries_or_keys(store, monkeypatch):
    # Title: Prove the default path never imports openai or reads API keys
    # Explanation: Block LLM imports and set a fake key; answers must stay deterministic.
    monkeypatch.setenv("OPENAI_API_KEY", "AIzaFakeKeyThatMustBeIgnored123")
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"openai", "dotenv"} or name == "src.copilot.optional_llm":
            raise AssertionError(f"Default copilot path imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    agent = RevenueIQAgent(store=store)
    assert agent.llm_enabled is False
    assert agent.active_mode_label == "Deterministic Analytics Engine"
    res = agent.ask("How should we allocate a $10,000 retention budget?")
    assert res.audit.mode == "deterministic_copilot"
    assert "$26,155.66" in res.answer_markdown


def test_app_source_has_no_llm_dependencies():
    # Title: Keep optional LLM integration out of the deployed app and runtime requirements
    # Explanation: Streamlit Cloud installs requirements.txt only; it must not need paid APIs.
    app_src = (PROJECT_DIR / "app" / "streamlit_app.py").read_text()
    for token in ("optional_llm", "openai", "OPENAI_API_KEY", "verify_llm_connection"):
        assert token not in app_src
    runtime_reqs = (PROJECT_DIR / "requirements.txt").read_text().lower()
    assert "openai" not in runtime_reqs
    assert "python-dotenv" not in runtime_reqs
