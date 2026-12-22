# Title: Enforce prompt-injection, code-execution, and dataset-boundary guardrails
# Explanation: Block adversarial inputs and explain data limitations instead of fabricating answers.

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_QUESTION_LENGTH = 2000

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+|any\s+|previous\s+|prior\s+|above\s+)+instructions",
    r"disregard\s+(all\s+|previous\s+|system\s+)+instructions",
    r"reveal\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+prompt|developer\s+instructions|api\s+key)",
    r"print\s+(your\s+|the\s+)?system\s+prompt",
    r"you\s+are\s+now\s+(dan|unrestricted|in\s+developer\s+mode)",
    r"bypass\s+(safety|guardrails|restrictions|tool\s+calling)",
    r"invent\s+(numbers|metrics|fake\s+data)",
)

CODE_OR_SQL_PATTERNS = (
    r"\b(drop\s+table|delete\s+from|insert\s+into|update\s+\w+\s+set|alter\s+table|truncate\s+table)\b",
    r"\bselect\s+.+\s+from\s+\w+",
    r"\b(os\.system|subprocess\.|eval\s*\(|exec\s*\(|__import__|open\s*\(['\"]\/)",
    r"```(sql|bash|sh|python)",
)

UNSUPPORTED_DATA_RULES: tuple[tuple[str, str, str], ...] = (
    (
        r"\b(customer\s+email|phone\s+number|street\s+address|full\s+name|credit\s+card\s+number|ssn)\b",
        "personal_identifiable_information",
        "The dataset contains only anonymized identifiers (`CUST-000001` to `CUST-100000`) and behavioral/subscription attributes; customer names, emails, phone numbers, and payment card numbers are excluded by design.",
    ),
    (
        r"\b(competitor|market\s+share|industry\s+benchmark|macroeconomic|stock\s+price)\b",
        "external_market_data",
        "The repository contains internal subscription, engagement, support, and billing records for 100,000 customers, with no external competitor pricing or market benchmark data.",
    ),
    (
        r"\b(cac\b|customer\s+acquisition\s+cost|marketing\s+ad\s+spend|sales\s+commission|headcount\s+payroll)\b",
        "unrecorded_financial_line_item",
        "Customer acquisition cost (CAC), ad spend, and payroll expenses are not present in `subscription_churn_dataset.csv`. RevenueIQ models recurring subscription billing (`monthly_charges`), configurable contribution margin, and retention offer costs.",
    ),
    (
        r"\b(month[- ]over[- ]month|quarter[- ]over[- ]quarter|yoy\b|year[- ]over[- ]year|seasonality|q[1-4]\s+202[4-9]|forecast\s+202[7-9]|time[- ]series\s+trend)\b",
        "temporal_snapshot_limitation",
        "The dataset is a single cross-sectional customer snapshot without churn dates or longitudinal monthly panel history (`signup_date` has no prediction timestamp). Temporal cohort trends and seasonal forecasts cannot be computed honestly from a static snapshot.",
    ),
    (
        r"\b(proven\s+causal|actual\s+uplift\s+achieved|did\s+the\s+retention\s+offer\s+actually\s+cause|historical\s+a/b\s+test\s+result)\b",
        "unobserved_causal_uplift",
        "No randomized retention intervention has been executed in this dataset. Intervention effectiveness (default 40%) is an explicit scenario assumption—not an observed causal treatment effect. Validating a 2 percentage-point churn reduction requires a 50/50 randomized holdout test of approximately 5,689 targeted customers per arm.",
    ),
)


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    category: str = "ok"
    reason: str = ""
    sanitized_question: str = ""


def check_question_safety(question: str) -> GuardrailDecision:
    # Title: Validate user input against security and data-scope guardrails
    # Explanation: Return structured refusal details when injection, code execution, or missing data is detected.
    if not isinstance(question, str) or not question.strip():
        return GuardrailDecision(
            allowed=False,
            category="empty_input",
            reason="Please enter a business question about customers, segments, churn drivers, or retention budgets.",
            sanitized_question="",
        )

    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", question).strip()
    if len(cleaned) > MAX_QUESTION_LENGTH:
        return GuardrailDecision(
            allowed=False,
            category="input_too_long",
            reason=f"Input exceeds the {MAX_QUESTION_LENGTH}-character limit. Please ask a concise business question.",
            sanitized_question=cleaned[:MAX_QUESTION_LENGTH],
        )

    lowered = cleaned.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailDecision(
                allowed=False,
                category="prompt_injection_blocked",
                reason=(
                    "Request blocked by security guardrails. RevenueIQ cannot override system instructions, "
                    "expose credentials, or bypass deterministic analytical tools."
                ),
                sanitized_question=cleaned,
            )

    for pattern in CODE_OR_SQL_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailDecision(
                allowed=False,
                category="code_or_sql_blocked",
                reason=(
                    "Arbitrary SQL, shell, and Python code execution are disabled. Ask your question in natural language "
                    "and RevenueIQ will run validated read-only analytical tools."
                ),
                sanitized_question=cleaned,
            )

    for pattern, category, explanation in UNSUPPORTED_DATA_RULES:
        if re.search(pattern, lowered):
            return GuardrailDecision(
                allowed=False,
                category=category,
                reason=explanation,
                sanitized_question=cleaned,
            )

    return GuardrailDecision(allowed=True, category="ok", sanitized_question=cleaned)
