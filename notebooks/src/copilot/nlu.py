# Title: Deterministic natural-language understanding for the Intelligent Analytics Copilot
# Explanation: Normalize synonyms, classify intent, detect follow-ups, and recognize out-of-scope questions.

from __future__ import annotations

import re
from dataclasses import dataclass, field

SYNONYM_RULES: tuple[tuple[str, str], ...] = (
    (r"\b(\d+(?:\.\d+)?)\s*(?:percent|pct)\b", r"\1%"),
    (r"\be-?mail(?:ing|ed|s)?\b", "email"),
    (r"\b(?:big\s+spenders|biggest\s+spenders|vips?|whales|top\s+payers)\b", "most expensive customers"),
    (r"\b(?:predictive\s+model|ai\s+model|ml\s+algorithm|the\s+algorithm|risk\s+model)\b", "prediction model"),
    (
        r"\b(?:how\s+good\s+is\s+the\s+model|how\s+reliable\s+is\s+the\s+model|can\s+we\s+trust\s+the\s+model|model\s+quality|model\s+accuracy)\b",
        "model performance",
    ),
    (
        r"\b(?:board\s+report|ceo\s+briefing|leadership\s+briefing|big\s+picture|state\s+of\s+(?:the\s+)?business|summari[sz]e\s+(?:the\s+)?(?:business|retention|situation)|overall\s+summary)\b",
        "executive summary",
    ),
    (
        r"\b(?:who\s+should\s+we\s+(?:target|contact|call|reach\s+out\s+to)|who\s+to\s+(?:target|contact|call))\b",
        "which customers should we prioritize with the retention budget",
    ),
    (
        r"\b(?:money|arr|mrr|income|revenue)\s+(?:is\s+)?(?:at\s+stake|in\s+danger|at\s+risk)\b|\bexposed\s+revenue\b|\brevenue\s+(?:could|might)\s+we\s+lose\b",
        "revenue at risk",
    ),
    (r"\b(?:churn\s+risk|churn\s+likelihood|likelihood\s+of\s+churn(?:ing)?|chance\s+of\s+churn(?:ing)?)\b", "churn probability"),
    (r"\b(?:most\s+likely\s+to\s+(?:churn|leave|cancel|quit))\b", "riskiest customers"),
    (r"\b(?:attrition|defections?|cancell?ations?(?![-\s]page))\b", "churn"),
    (r"\b(?:leaving|cancel(?:l?ing|s)?|quitting)\b", "churning"),
    (r"\b(?:subscribers|clients|accounts|users)\b", "customers"),
    (r"\b(?:region|regions|geography|geographies|markets?)\b", "country"),
    (r"\b(?:coupon|voucher|incentive|discount)\s+cost\b", "offer cost"),
    (r"\b(?:save\s+rate|success\s+rate|uplift\s+rate|offer\s+effectiveness)\b", "effectiveness"),
    (r"\b(?:spend|invest|deploy)\s+(?=\$)", "allocate a budget of "),
    (r"(?<![\$\d.])(\d+(?:\.\d+)?)\s*k\s+(?=(?:retention\s+)?budget\b)", r"$\1k "),
    (r"\bbudget\s+(of|is|to|at)\s+(?=\d)", r"budget \1 $"),
)

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "customer_analysis": (r"\bcust[-_ ]?\d", r"\b(?:customer|account|client)\s*#?\s*\d", r"\bthis\s+customer\b", r"\bthis\s+prediction\b"),
    "ml_vs_baseline": (r"\bmost\s+expensive\b", r"\bhighest[- ]paying\b", r"\bprediction\s+model\b", r"\bmachine\s+learning\b", r"\bheuristic\b"),
    "strategy_equivalence": (r"\brevenue[- ]based\b.*\bprofit[- ]based\b", r"\bprofit[- ]based\b.*\brevenue[- ]based\b"),
    "model_performance": (
        r"\bmodel\s+performance\b",
        r"\broc\s*auc\b",
        r"\baverage\s+precision\b",
        r"\bbrier\b",
        r"\bcalibrat",
        r"\baccura",
        r"\bshap\b",
    ),
    "executive_summary": (r"\bexecutive\s+summary\b", r"\bbiggest\s+retention\s+risks\b", r"\bleadership\b", r"\bpriorities\s+for\s+leadership\b"),
    "segment_comparison": (r"\bcompare\b", r"\bversus\b", r"\bvs\.?\b", r"\bdifference\s+between\b"),
    "high_risk_list": (r"\bhigh[- ]risk\s+customers\b", r"\briskiest\b", r"\btop\s+\d+\b", r"\bat[- ]risk\s+customers\b"),
    "budget_simulation": (
        r"\bbudget\b",
        r"\ballocate\b",
        r"\bsimulat",
        r"\beffectiveness\b",
        r"\boffer\s+cost\b",
        r"\broi\b",
        r"\bprofit\b",
        r"\bstrateg",
        r"\bprioriti",
        r"\bwhat\s+if\b",
    ),
    "revenue_risk": (r"\brevenue\s+at\s+risk\b", r"\brevenue\s+exposure\b", r"\bexposure\b", r"\bbroken\s+down\s+by\b", r"\bby\s+country\b"),
    "segment_analysis": (r"\bsegment\b", r"\bdrivers?\b", r"\banaly[sz]e\b", r"\bcohort\b"),
}

INTENT_ANCHORS: dict[str, str] = {
    "customer_analysis": "this customer",
    "ml_vs_baseline": "prediction model vs most expensive customers",
    "strategy_equivalence": "why do revenue-based and profit-based strategies give the same result",
    "model_performance": "model performance",
    "executive_summary": "executive summary",
    "segment_comparison": "compare",
    "high_risk_list": "high-risk customers",
    "budget_simulation": "simulate the retention budget strategy",
    "revenue_risk": "revenue at risk",
    "segment_analysis": "segment",
}

INTENT_LABELS: dict[str, str] = {
    "customer_analysis": "Customer-level analysis",
    "ml_vs_baseline": "ML vs. billing-only baseline",
    "strategy_equivalence": "Strategy methodology",
    "model_performance": "Model validation",
    "executive_summary": "Executive summary",
    "segment_comparison": "Segment comparison",
    "high_risk_list": "High-risk customer list",
    "budget_simulation": "Budget simulation & optimization",
    "revenue_risk": "Revenue exposure",
    "segment_analysis": "Segment analysis",
    "help": "Capabilities overview",
    "out_of_scope": "Out of scope",
}

DOMAIN_TERMS = re.compile(
    r"\b(?:churn\w*|customers?|revenue|risk\w*|retention|retain\w*|segments?|tiers?|plans?|contracts?|budget|offers?|"
    r"profit\w*|roi|model|shap|drivers?|strateg\w*|campaign\w*|summary|kpis?|arr|mrr|subscription\w*|emails?|"
    r"priorit\w*|simulat\w*|effectiveness|margin|costs?|exposure|performance|precision|calibrat\w*|enterprise|"
    r"premium|standard|basic|monthly|annual|quarterly|country|tenure|auto[- ]?renew|payment\w*|tickets?|"
    r"sentiment|engagement|activity|cohort|business|leadership|executive|dashboard|predict\w*|probabilit\w*|"
    r"expensive|valuable|value|accounts?|target\w*|cust[-_ ]?\d+)\b",
    re.IGNORECASE,
)

HELP_PATTERN = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|help|what\s+can\s+you\s+do|how\s+do(?:es)?\s+(?:this|you)\s+work|"
    r"who\s+are\s+you|what\s+are\s+you|what\s+should\s+i\s+ask|example\s+questions?)\b[\s!?.]*",
    re.IGNORECASE,
)

FOLLOW_UP_CUE = re.compile(
    r"^\s*(?:and|also|what\s+about|how\s+about|what\s+if|same\s+(?:for|but)|now|ok(?:ay)?|then|instead|"
    r"for|only|just|show\s+me\s+(?:the\s+)?same)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IntentResult:
    name: str
    confidence: float
    scores: dict[str, int] = field(default_factory=dict)

    @property
    def label(self) -> str:
        # Title: Return a human-readable intent label
        # Explanation: Display recognized intent in the audit trail and UI.
        return INTENT_LABELS.get(self.name, self.name.replace("_", " ").title())


def normalize_question(question: str) -> str:
    # Title: Canonicalize business synonyms into planner vocabulary
    # Explanation: Map phrases like attrition, VIPs, or spend $X into recognized analytical terms.
    text = re.sub(r"\s+", " ", question.strip().lower())
    for pattern, replacement in SYNONYM_RULES:
        text = re.sub(pattern, replacement, text)
    return text


def classify_intent(normalized: str) -> IntentResult:
    # Title: Score analytical intents with weighted keyword matching
    # Explanation: Return the dominant intent and a confidence ratio for routing and audit display.
    scores: dict[str, int] = {}
    for intent, patterns in INTENT_KEYWORDS.items():
        hits = sum(1 for p in patterns if re.search(p, normalized))
        if hits:
            scores[intent] = hits
    if not scores:
        return IntentResult(name="none", confidence=0.0, scores={})
    priority = list(INTENT_KEYWORDS.keys())
    best = max(scores, key=lambda k: (scores[k], -priority.index(k)))
    confidence = round(scores[best] / max(1, sum(scores.values())), 2)
    return IntentResult(name=best, confidence=confidence, scores=scores)


def is_help_request(question: str) -> bool:
    # Title: Detect greetings and capability questions
    # Explanation: Answer "hi" or "what can you do" with a guided capabilities overview.
    cleaned = question.strip()
    return bool(HELP_PATTERN.fullmatch(cleaned)) or bool(
        re.fullmatch(r"(?i)\s*(?:what\s+can\s+you\s+(?:do|answer|help\s+with)|help\s+me)\s*[?.!]*\s*", cleaned)
    )


def is_follow_up(normalized: str) -> bool:
    # Title: Detect short or cue-led follow-up questions
    # Explanation: Recognize "what about Premium?" or "and by contract?" as continuations.
    return bool(FOLLOW_UP_CUE.search(normalized)) or len(normalized.split()) <= 5


def is_out_of_scope(normalized: str, has_context: bool) -> bool:
    # Title: Identify questions unrelated to customer retention analytics
    # Explanation: Avoid forcing weather, coding, or trivia questions into analytical tools.
    if DOMAIN_TERMS.search(normalized):
        return False
    if has_context and is_follow_up(normalized):
        return False
    return True


def intent_from_tools(tool_names: list[str], arguments: list[dict] | None = None) -> str | None:
    # Title: Infer the executed intent from the tool plan
    # Explanation: Store the last analytical intent so follow-up questions can inherit it.
    if not tool_names:
        return None
    first = tool_names[0]
    args0 = (arguments or [{}])[0] or {}
    if first.startswith("get_customer_"):
        return "customer_analysis"
    if first == "simulate_retention_strategy" and args0.get("comparison_customer_count"):
        return "ml_vs_baseline"
    mapping = {
        "simulate_retention_strategy": "budget_simulation",
        "get_retention_priorities": "budget_simulation",
        "get_revenue_at_risk": "revenue_risk",
        "compare_customer_segments": "segment_comparison",
        "get_high_risk_customers": "high_risk_list",
        "get_segment_analysis": "segment_analysis",
        "get_model_performance": "model_performance",
        "generate_executive_summary": "executive_summary",
    }
    return mapping.get(first)


def resolve_follow_up(normalized: str, last_intent: str | None) -> str:
    # Title: Anchor an ambiguous follow-up to the previous analytical intent
    # Explanation: Prefix the inherited intent phrase so existing routing reuses context.
    if not last_intent or last_intent not in INTENT_ANCHORS:
        return normalized
    if not is_follow_up(normalized):
        return normalized
    if classify_intent(normalized).name != "none":
        return normalized
    return f"{INTENT_ANCHORS[last_intent]} {normalized}"
