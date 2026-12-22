# Title: Optional OpenAI-compatible LLM adapter kept outside the core application
# Explanation: Provide opt-in LLM tool calling; the deployed app never imports this module.

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config import PROJECT_DIR
from src.copilot.config import get_logger
from src.copilot.planner import (
    build_artifacts_from_outputs,
    build_executive_presentation,
    synthesize_deterministic_markdown,
)
from src.copilot.schemas import CopilotResponse
from src.copilot.tools import execute_tool, get_openai_tool_schemas

if TYPE_CHECKING:  # pragma: no cover
    from src.copilot.agent import RevenueIQAgent

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are RevenueIQ, an executive Revenue & Retention analytics assistant for a SaaS subscription business.
CRITICAL RULES:
1. NEVER calculate, estimate, or invent numbers yourself. Always invoke the approved Python analytical tools to obtain exact metrics.
2. Execute multiple tools in sequence whenever a question spans customer profiles, SHAP drivers, segment comparisons, model validation, and financial simulations.
3. Structure EVERY analytical response into these five concise executive sections:
   ### 1. Direct Answer
   ### 2. Supporting Data
   ### 3. Business & Financial Implications
   ### 4. Recommended Actions
   ### 5. Assumptions & Limitations
4. Explicitly distinguish observed snapshot churn, calibrated cross-sectional churn propensity, and simulated scenario outcomes.
5. HORIZON METHODOLOGY: `churn_probability` is calibrated on a static cross-sectional snapshot (no churn dates), whereas `12-month revenue` is annualized recurring billing. Never describe it as a validated 12-month churn probability.
6. When comparing ML targeting against the most expensive customers, cite `non_ml_expensive_baseline`. When asked why revenue-based and profit-based strategies coincide, cite `strategy_equivalence`.
7. Never claim SHAP attributions or assumed intervention effectiveness are proven causal effects.
8. If expected incremental profit for a paid offer is <= $0, recommend low-cost automated nudges instead.
9. If the dataset cannot support a request, state the limitation clearly instead of guessing."""

_PLACEHOLDER_PREFIXES = (
    "your_",
    "sk-your",
    "<",
    "cole_",
    "paste_",
    "replace_",
    "insert_",
    "changeme",
    "example",
    "todo",
)


@dataclass(frozen=True)
class LLMSettings:
    api_key: str | None = field(default=None, repr=False)
    model: str = "gpt-4o-mini"
    base_url: str | None = None
    temperature: float = 0.0

    @property
    def is_configured(self) -> bool:
        # Title: Check whether a non-placeholder API key exists
        # Explanation: Avoid network calls when credentials are missing or still template text.
        if not self.api_key:
            return False
        cleaned = self.api_key.strip().strip("'\"")
        if not cleaned:
            return False
        lowered = cleaned.lower()
        if lowered.startswith(_PLACEHOLDER_PREFIXES):
            return False
        return "api_key_here" not in lowered and "api_key_do_gemini" not in lowered

    @property
    def is_gemini(self) -> bool:
        # Title: Detect whether settings target Google Gemini
        # Explanation: Match Gemini model names or Google's OpenAI-compatible endpoint.
        url = (self.base_url or "").lower()
        return "generativelanguage.googleapis.com" in url or "gemini" in (self.model or "").lower()

    @property
    def provider_status_label(self) -> str:
        # Title: Return status label for a connected provider
        # Explanation: Show "Generative AI — Gemini" for Gemini, else the model name.
        return "Generative AI — Gemini" if self.is_gemini else f"Generative AI — {self.model}"


@dataclass(frozen=True)
class LLMConnectionStatus:
    connected: bool
    status_label: str
    provider: str
    model: str
    base_url: str | None
    detail: str


_CONNECTION_CACHE: dict[tuple[str, str, str], LLMConnectionStatus] = {}


def sanitize_error_message(message: str, api_key: str | None = None) -> str:
    # Title: Redact API credentials from diagnostic strings
    # Explanation: Guarantee raw secret tokens are never logged or displayed.
    safe = str(message or "")
    if api_key:
        cleaned = api_key.strip().strip("'\"")
        if len(cleaned) >= 6:
            safe = safe.replace(cleaned, "[REDACTED]")
    return safe


def _read_secret(key_name: str, dotenv_path: Path | None = None) -> str | None:
    # Title: Read a secret from environment, .env file, or Streamlit secrets
    # Explanation: Keep credentials server-side; python-dotenv is optional.
    env_val = os.environ.get(key_name)
    if env_val:
        return env_val.strip()
    target_env = dotenv_path or (PROJECT_DIR / ".env")
    if target_env.exists():
        try:
            from dotenv import dotenv_values

            file_val = dotenv_values(target_env).get(key_name)
            if file_val:
                return str(file_val).strip()
        except Exception:
            pass
    try:
        import streamlit as st

        if key_name in st.secrets:
            val = st.secrets[key_name]
            return str(val).strip() if val else None
    except Exception:
        return None
    return None


def get_llm_settings(api_key_override: str | None = None, *, dotenv_path: Path | None = None) -> LLMSettings:
    # Title: Resolve OPENAI_API_KEY, OPENAI_BASE_URL, and REVENUEIQ_LLM_MODEL
    # Explanation: Build LLM settings only when the optional integration is explicitly used.
    key = (
        api_key_override
        or _read_secret("OPENAI_API_KEY", dotenv_path)
        or _read_secret("REVENUEIQ_API_KEY", dotenv_path)
    )
    model = _read_secret("REVENUEIQ_LLM_MODEL", dotenv_path) or "gpt-4o-mini"
    base_url = _read_secret("OPENAI_BASE_URL", dotenv_path) or None
    return LLMSettings(api_key=key, model=model, base_url=base_url, temperature=0.0)


def _cache_key(settings: LLMSettings) -> tuple[str, str, str]:
    # Title: Hash credentials into a non-reversible cache key
    # Explanation: Never store raw API keys in memory caches.
    digest = hashlib.sha256((settings.api_key or "").strip().encode("utf-8")).hexdigest()[:16]
    return (digest, settings.base_url or "", settings.model)


def record_runtime_llm_outcome(settings: LLMSettings, connected: bool, detail: str = "") -> LLMConnectionStatus:
    # Title: Cache the latest live LLM outcome
    # Explanation: Keep connection status aligned with actual request success or failure.
    status = LLMConnectionStatus(
        connected=connected,
        status_label=settings.provider_status_label if connected else "Offline Deterministic Fallback",
        provider="gemini" if settings.is_gemini else ("openai_compatible" if connected else "offline"),
        model=settings.model,
        base_url=settings.base_url,
        detail=sanitize_error_message(detail, settings.api_key) or ("Connected." if connected else "Unavailable."),
    )
    if settings.is_configured:
        _CONNECTION_CACHE[_cache_key(settings)] = status
    return status


def verify_llm_connection(
    settings: LLMSettings | None = None,
    *,
    client: Any | None = None,
    use_cache: bool = True,
) -> LLMConnectionStatus:
    # Title: Probe LLM endpoint connectivity without exposing credentials
    # Explanation: Send a tiny request and report connection status safely.
    cfg = settings or get_llm_settings()
    if client is not None and not hasattr(client, "models"):
        return LLMConnectionStatus(True, cfg.provider_status_label, "injected", cfg.model, cfg.base_url, "Injected client.")
    if not cfg.is_configured and client is None:
        return LLMConnectionStatus(
            False, "Offline Deterministic Fallback", "offline", cfg.model, cfg.base_url, "No valid API key configured."
        )
    key = _cache_key(cfg)
    if use_cache and client is None and key in _CONNECTION_CACHE:
        return _CONNECTION_CACHE[key]
    try:
        active = client or build_client(cfg, timeout=10.0)
        active.chat.completions.create(
            model=cfg.model, messages=[{"role": "user", "content": "Reply OK."}], max_tokens=5, temperature=0.0
        )
        return record_runtime_llm_outcome(cfg, True, f"Verified {cfg.model}.")
    except Exception as exc:
        return record_runtime_llm_outcome(cfg, False, f"{type(exc).__name__}: {exc}")


def build_client(settings: LLMSettings, timeout: float = 45.0) -> Any:
    # Title: Instantiate an OpenAI-compatible client lazily
    # Explanation: Import openai only when the optional integration is used.
    from openai import OpenAI

    kwargs: dict[str, Any] = {
        "api_key": settings.api_key.strip().strip("'\"") if settings.api_key else None,
        "timeout": timeout,
        "max_retries": 1,
    }
    if settings.base_url:
        kwargs["base_url"] = settings.base_url
    return OpenAI(**kwargs)


def _collect_numbers(obj: Any, bucket: list[float]) -> None:
    # Title: Recursively collect numeric values from tool payloads
    # Explanation: Build the grounded reference set for dollar-claim verification.
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        bucket.append(abs(float(obj)))
        return
    if isinstance(obj, str):
        for m in re.finditer(r"\$?\s*([\d,]+(?:\.\d+)?)", obj):
            raw = m.group(1).replace(",", "")
            try:
                bucket.append(abs(float(raw)))
            except ValueError:
                pass
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, bucket)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_numbers(item, bucket)


def has_ungrounded_dollar_claims(text: str, tool_outputs: list[dict[str, Any]], question: str = "") -> bool:
    # Title: Detect fabricated dollar amounts absent from tool outputs
    # Explanation: Reject LLM prose that cites currency figures no tool returned.
    grounded: list[float] = []
    if question:
        _collect_numbers(question, grounded)
    for entry in tool_outputs:
        _collect_numbers(entry.get("arguments"), grounded)
        _collect_numbers(entry.get("output"), grounded)
    if not grounded:
        return True
    for match in re.finditer(r"\$\s*([\d,]+(?:\.\d+)?)\s*([kKmM])?\b", text):
        suffix = (match.group(2) or "").lower()
        mult = 1_000.0 if suffix == "k" else (1_000_000.0 if suffix == "m" else 1.0)
        claimed = float(match.group(1).replace(",", "")) * mult
        if claimed < 100.0:
            continue
        tol = 0.025 if suffix else 0.01
        if not any(abs(claimed - ref) <= max(1.5, tol * max(ref, 1.0)) for ref in grounded):
            return True
    return False


def _serialize_assistant_tool_message(msg: Any, tool_calls: list[Any], step: int) -> tuple[dict[str, Any], list[str]]:
    # Title: Serialize assistant tool-call message with provider metadata
    # Explanation: Preserve Gemini extra_content/thought_signature fields across tool rounds.
    call_ids = [getattr(tc, "id", None) or f"call_{step}_{idx}" for idx, tc in enumerate(tool_calls)]
    if hasattr(msg, "model_dump"):
        dumped = msg.model_dump(exclude_none=True)
        dumped["role"] = "assistant"
        dumped["content"] = msg.content or ""
        raw_tcs = dumped.get("tool_calls") or []
        for idx, tc_dict in enumerate(raw_tcs):
            tc_dict["id"] = call_ids[idx]
            tc_dict.setdefault("type", "function")
        dumped["tool_calls"] = raw_tcs
        return dumped, call_ids
    calls: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        entry: dict[str, Any] = {
            "id": call_ids[idx],
            "type": "function",
            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
        }
        extra = getattr(tc, "extra_content", None)
        if extra is not None:
            entry["extra_content"] = extra
        calls.append(entry)
    return {"role": "assistant", "content": msg.content or "", "tool_calls": calls}, call_ids


def run_llm_turn(agent: RevenueIQAgent, question: str, client: Any, settings: LLMSettings) -> CopilotResponse:
    # Title: Execute a multi-step LLM tool-calling turn with grounding verification
    # Explanation: The LLM selects tools; Python computes numbers; ungrounded prose is replaced.
    context_hint = (
        f"Current context defaults: last_customer_id={agent.context.last_customer_id}, "
        f"last_filters={agent.context.last_filters.summary_dict()}, "
        f"financial_assumptions={agent.context.last_assumptions.model_dump()}."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + context_hint},
        *agent.context.messages[-6:],
        {"role": "user", "content": question},
    ]
    tools_schema = get_openai_tool_schemas()
    tool_outputs: list[dict[str, Any]] = []
    final_text = ""

    for step in range(5):
        response = client.chat.completions.create(
            model=settings.model,
            messages=messages,
            tools=tools_schema,
            tool_choice="auto",
            temperature=settings.temperature,
        )
        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            final_text = msg.content or ""
            break
        assistant_entry, call_ids = _serialize_assistant_tool_message(msg, tool_calls, step)
        messages.append(assistant_entry)
        for idx, tc in enumerate(tool_calls):
            try:
                parsed_args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                parsed_args = {}
            result = execute_tool(tc.function.name, parsed_args, store=agent.store)
            tool_outputs.append({"tool": tc.function.name, "arguments": parsed_args, "output": result})
            messages.append(
                {"role": "tool", "tool_call_id": call_ids[idx], "name": tc.function.name, "content": json.dumps(result)}
            )

    record_runtime_llm_outcome(settings, True, f"Verified {settings.model} tool calling.")
    valid_outputs = [e for e in tool_outputs if e["output"].get("status") != "error"]
    if not valid_outputs:
        logger.info("LLM executed no valid tools; answering with the deterministic engine.")
        return agent.run_deterministic(question)
    if not final_text.strip() or has_ungrounded_dollar_claims(final_text, valid_outputs, question=question):
        logger.info("Replacing empty or ungrounded LLM prose with deterministic synthesis.")
        final_text = synthesize_deterministic_markdown(question, valid_outputs)

    agent.update_context_from_turn(question, final_text, valid_outputs)
    charts, tables = build_artifacts_from_outputs(valid_outputs)
    audit = agent.build_audit("llm_tool_calling", settings.model, tool_outputs)
    return CopilotResponse(
        answer_markdown=final_text,
        audit=audit,
        charts=charts,
        tables=tables,
        raw_tool_outputs=tool_outputs,
        **build_executive_presentation(question, final_text, valid_outputs),
    )
