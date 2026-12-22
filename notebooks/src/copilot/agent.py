# Title: Orchestrate the Intelligent Analytics Copilot with a deterministic engine
# Explanation: Route questions to validated tools via guardrails, NLU, and context; LLM use is opt-in only.

from __future__ import annotations

from typing import Any

from src.copilot.config import COPILOT_ENGINE, get_logger
from src.copilot.finance import METRIC_DEFINITIONS
from src.copilot.guardrails import check_question_safety
from src.copilot.nlu import INTENT_LABELS, classify_intent, intent_from_tools, is_help_request, is_out_of_scope
from src.copilot.planner import (
    ConversationContext,
    build_artifacts_from_outputs,
    build_executive_presentation,
    extract_assumptions,
    extract_customer_id,
    extract_filters,
    plan_tool_calls,
    prepare_question,
    synthesize_deterministic_markdown,
)
from src.copilot.schemas import AuditTrail, CopilotResponse, FinancialAssumptions
from src.copilot.store import AnalyticsStore, get_store
from src.copilot.tools import execute_tool

logger = get_logger(__name__)

CAPABILITIES_MD = (
    "- **Customer-level analysis:** *Why is customer 43640 likely to churn?* (calibrated propensity, SHAP drivers, offer ROI)\n"
    "- **Segment analysis & comparisons:** *Compare monthly and annual customers* or *Compare all plan tiers*\n"
    "- **Revenue exposure:** *How much revenue is at risk by country?*\n"
    "- **Budget optimization:** *How should we allocate a $10,000 retention budget?*\n"
    "- **Scenario stress tests:** *What if effectiveness drops by 20%?* or *What if the offer costs $35?*\n"
    "- **ML vs. heuristics:** *Does the model beat emailing the 500 most expensive customers?*\n"
    "- **Model validation & executive briefings:** *How accurate is the model?* or *Generate an executive summary*"
)


class RevenueIQAgent:
    def __init__(
        self,
        store: AnalyticsStore | None = None,
        llm_settings: Any | None = None,
        llm_client: Any | None = None,
        default_assumptions: FinancialAssumptions | None = None,
    ) -> None:
        # Title: Initialize the copilot with store, context, and optional LLM hooks
        # Explanation: Default execution is fully deterministic; LLM runs only when explicitly configured.
        self.store = store or get_store()
        self.llm_settings = llm_settings
        self._llm_client = llm_client
        self._default_assumptions = (default_assumptions or FinancialAssumptions()).model_copy()
        self.context = ConversationContext(last_assumptions=self._default_assumptions.model_copy())

    @property
    def llm_enabled(self) -> bool:
        # Title: Report whether optional LLM tool calling is active
        # Explanation: True only with an injected client or explicitly configured settings.
        if self._llm_client is not None:
            return True
        return bool(self.llm_settings is not None and getattr(self.llm_settings, "is_configured", False))

    @property
    def active_mode_label(self) -> str:
        # Title: Describe the active copilot engine
        # Explanation: Deterministic analytics by default; optional LLM label only when enabled.
        if self.llm_enabled and self.llm_settings is not None:
            return self.llm_settings.provider_status_label
        return "Deterministic Analytics Engine"

    def reset_context(self, default_assumptions: FinancialAssumptions | None = None) -> None:
        # Title: Clear conversation history and active context
        # Explanation: Reset state cleanly when the user starts a fresh conversation.
        if default_assumptions is not None:
            self._default_assumptions = default_assumptions.model_copy()
        self.context = ConversationContext(last_assumptions=self._default_assumptions.model_copy())

    def sync_assumptions(self, assumptions: FinancialAssumptions) -> None:
        # Title: Synchronize dashboard financial defaults into copilot context
        # Explanation: Keep simulator budget, offer cost, effectiveness, and tier overrides aligned with chat.
        self.context.last_assumptions = assumptions.model_copy()

    def _get_client(self) -> Any | None:
        # Title: Resolve the optional LLM client
        # Explanation: Import the optional adapter lazily so the core app never needs openai.
        if self._llm_client is not None:
            return self._llm_client
        if not self.llm_enabled:
            return None
        try:
            from src.copilot.optional_llm import build_client

            self._llm_client = build_client(self.llm_settings)
            return self._llm_client
        except Exception as exc:  # pragma: no cover
            logger.warning("Optional LLM unavailable (%s); using deterministic engine.", type(exc).__name__)
            return None

    def ask(self, question: str) -> CopilotResponse:
        # Title: Process one natural-language business question end to end
        # Explanation: Apply guardrails, help and scope handling, then deterministic or optional LLM routing.
        decision = check_question_safety(question)
        if not decision.allowed:
            return self._boundary_response(question, decision.category, decision.reason, refusal=True)

        clean_q = decision.sanitized_question
        if is_help_request(clean_q):
            return self._boundary_response(
                clean_q,
                "help",
                "I'm the **Intelligent Analytics Copilot**: a deterministic engine that maps business questions to "
                "11 validated analytical tools over 100,000 customers. Here is what I can answer:",
                refusal=False,
            )

        resolved = prepare_question(clean_q, self.context)
        has_context = bool(self.context.last_intent or self.context.last_customer_id)
        if is_out_of_scope(resolved, has_context) and extract_customer_id(resolved, self.context) is None:
            return self._boundary_response(
                clean_q,
                "out_of_scope",
                "That question is outside RevenueIQ's scope. I analyze customer churn risk, revenue exposure, "
                "segments, retention budgets, and model validation for this subscription dataset.",
                refusal=True,
            )

        client = self._get_client()
        if client is not None:
            try:
                from src.copilot.optional_llm import run_llm_turn

                return run_llm_turn(self, clean_q, client, self.llm_settings)
            except Exception as exc:
                logger.warning("Optional LLM failed (%s); using deterministic engine.", type(exc).__name__)

        return self.run_deterministic(clean_q)

    def _boundary_response(self, question: str, category: str, reason: str, *, refusal: bool) -> CopilotResponse:
        # Title: Build graceful refusal, out-of-scope, or capabilities responses
        # Explanation: Explain limits clearly and suggest supported questions without running tools.
        md = (
            f"### 1. Direct Answer\n{reason}\n\n"
            "### 2. Supporting Data\n"
            f"- **Category:** `{category}`\n"
            "- **Dataset Scope:** 100,000 anonymized SaaS customers (`CUST-000001`–`CUST-100000`), 37 snapshot attributes, "
            "calibrated churn propensities, and configurable retention scenarios.\n\n"
            "### 3. Business & Financial Implications\n"
            "Every figure comes from validated Python tools; nothing is guessed or extrapolated beyond the data.\n\n"
            "### 4. Recommended Actions\n"
            f"{CAPABILITIES_MD}\n\n"
            "### 5. Assumptions & Limitations\n"
            f"- {reason if refusal else 'Answers are generated deterministically from the frozen model and financial engine.'}"
        )
        pres = build_executive_presentation(question, md, [])
        if not refusal:
            pres["executive_recommendation"] = f"{reason}\n\n{CAPABILITIES_MD}"
            pres["actions_markdown"] = ""
        return CopilotResponse(
            answer_markdown=md,
            audit=AuditTrail(
                mode="guardrail_refusal" if refusal else "deterministic_copilot",
                model_name="guardrail-v1" if refusal else COPILOT_ENGINE,
                tools_used=[],
                filters_applied={},
                customers_analyzed=0,
                metric_definitions=METRIC_DEFINITIONS,
                financial_assumptions=self.context.last_assumptions.model_dump(),
                intent=INTENT_LABELS.get(category, category),
            ),
            **pres,
        )

    def run_deterministic(self, question: str) -> CopilotResponse:
        # Title: Execute the deterministic multi-step tool plan and executive synthesis
        # Explanation: Default engine; requires no API keys or external services.
        resolved = prepare_question(question, self.context)
        planned = plan_tool_calls(resolved, self.context)
        tool_outputs: list[dict[str, Any]] = []
        for fn_name, fn_args in planned:
            result = execute_tool(fn_name, fn_args, store=self.store)
            tool_outputs.append({"tool": fn_name, "arguments": fn_args, "output": result})

        markdown = synthesize_deterministic_markdown(resolved, tool_outputs)
        intent = intent_from_tools([n for n, _ in planned], [a for _, a in planned]) or classify_intent(resolved).name
        self.update_context_from_turn(resolved, markdown, tool_outputs, intent=intent)
        charts, tables = build_artifacts_from_outputs(tool_outputs)
        audit = self.build_audit("deterministic_copilot", COPILOT_ENGINE, tool_outputs)
        audit.intent = INTENT_LABELS.get(intent, intent)
        audit.interpreted_question = resolved
        return CopilotResponse(
            answer_markdown=markdown,
            audit=audit,
            charts=charts,
            tables=tables,
            raw_tool_outputs=tool_outputs,
            **build_executive_presentation(resolved, markdown, tool_outputs),
        )

    def update_context_from_turn(
        self,
        question: str,
        answer_markdown: str,
        tool_outputs: list[dict[str, Any]],
        intent: str | None = None,
    ) -> None:
        # Title: Persist entities, filters, assumptions, and intent into conversation context
        # Explanation: Enable seamless follow-ups across customers, segments, and financial scenarios.
        cid = extract_customer_id(question, self.context)
        if cid:
            self.context.last_customer_id = cid
        updated_assumptions = extract_assumptions(question, self.context)
        for entry in tool_outputs:
            out = entry["output"]
            if out.get("customer_id") and out.get("status") == "ok":
                self.context.last_customer_id = out["customer_id"]
            if (
                "assumptions" in out
                and isinstance(out["assumptions"], dict)
                and not _is_comparison_budget_override(question, entry)
            ):
                updated_assumptions = FinancialAssumptions(**out["assumptions"])
            if "filters_applied" in out and isinstance(out["filters_applied"], dict) and len(out["filters_applied"]) > 1:
                self.context.last_filters = extract_filters(question, self.context)

        self.context.last_assumptions = updated_assumptions
        self.context.last_intent = intent or intent_from_tools(
            [e["tool"] for e in tool_outputs], [e["arguments"] for e in tool_outputs]
        ) or self.context.last_intent
        self.context.messages.append({"role": "user", "content": question})
        self.context.messages.append({"role": "assistant", "content": answer_markdown})

    def build_audit(self, mode: str, model_name: str, tool_outputs: list[dict[str, Any]]) -> AuditTrail:
        # Title: Construct transparent methodology and audit metadata
        # Explanation: Record exact tools called, filters, customer counts, and financial assumptions.
        tools_summary = [
            {"tool": e["tool"], "arguments": e["arguments"], "status": e["output"].get("status", "ok")}
            for e in tool_outputs
        ]
        customers_counts = [int(e["output"].get("customers_analyzed", 0)) for e in tool_outputs]
        filters_applied: dict[str, Any] = {}
        for e in tool_outputs:
            fa = e["output"].get("filters_applied")
            if isinstance(fa, dict) and fa:
                filters_applied.update(fa)
        return AuditTrail(
            mode=mode,  # type: ignore[arg-type]
            model_name=model_name,
            tools_used=tools_summary,
            filters_applied=filters_applied,
            customers_analyzed=max(customers_counts) if customers_counts else 0,
            metric_definitions=METRIC_DEFINITIONS,
            financial_assumptions=self.context.last_assumptions.model_dump(),
        )


def _is_comparison_budget_override(question: str, entry: dict[str, Any]) -> bool:
    # Title: Check whether a simulation used an implied headcount budget without user $ override
    # Explanation: Avoid overwriting user budget state when answering a pure N-customer heuristic comparison.
    return bool(
        entry.get("arguments", {}).get("comparison_customer_count")
        and "$" not in question
        and "budget" not in question.lower()
    )
