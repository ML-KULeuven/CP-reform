import time
from typing import Any

from ..config import LLMConfig, effective_request_timeout_s
from ..token_budget import resolve_token_budget
from ..types import LLMExchange
from .common import extract_usage_int, prompt_cache_miss_tokens, retry_call, to_raw_payload


class OpenAIResponsesProvider:
    def __init__(self, api_key: str | None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)

    def generate(self, messages: list[dict[str, str]], config: LLMConfig) -> LLMExchange:
        timeout_s = effective_request_timeout_s(config)
        token_budget = resolve_token_budget(messages, config)
        kwargs: dict[str, Any] = {
            "model": config.model,
            "input": messages,
            "max_output_tokens": token_budget.effective_max_output_tokens,
        }
        if config.temperature is not None:
            kwargs["temperature"] = config.temperature
        if config.reasoning_enabled:
            kwargs["reasoning"] = {"effort": config.reasoning_effort, "summary": "auto"}
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        started_at = time.perf_counter()
        response = retry_call(
            lambda: self.client.responses.create(**kwargs),
            config.max_retries,
            overall_timeout_s=timeout_s,
        )
        latency_s = time.perf_counter() - started_at
        usage = getattr(response, "usage", None)
        raw_payload = to_raw_payload(response)
        prompt_tokens = getattr(usage, "input_tokens", None) if usage else None
        prompt_cache_hit_tokens = _extract_prompt_cache_hit_tokens(usage, raw_payload)
        return LLMExchange(
            provider="openai",
            model=config.model,
            messages=messages,
            content=getattr(response, "output_text", "") or "",
            reasoning=_extract_reasoning_summary(response),
            finish_reason=getattr(response, "status", None),
            prompt_tokens=prompt_tokens,
            completion_tokens=getattr(usage, "output_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            requested_params=dict(kwargs),
            effective_params=_extract_effective_params(kwargs, raw_payload),
            resolved_model=_extract_resolved_model(response, raw_payload),
            reasoning_requested=bool(config.reasoning_enabled),
            reasoning_tokens=_extract_reasoning_tokens(usage, raw_payload),
            prompt_cache_hit_tokens=prompt_cache_hit_tokens,
            prompt_cache_miss_tokens=prompt_cache_miss_tokens(prompt_tokens, prompt_cache_hit_tokens, None),
            provider_incomplete_reason=_extract_incomplete_reason(raw_payload),
            latency_s=latency_s,
            token_budget=token_budget.to_dict(),
            raw_payload=raw_payload,
        )


def _extract_reasoning_summary(response: Any) -> str | None:
    output_items = getattr(response, "output", None) or []
    parts: list[str] = []
    for item in output_items:
        if getattr(item, "type", None) != "reasoning":
            continue
        summaries = getattr(item, "summary", None) or []
        for summary in summaries:
            text = getattr(summary, "text", None)
            if text:
                parts.append(str(text))
        contents = getattr(item, "content", None) or []
        for content in contents:
            if getattr(content, "type", None) == "reasoning_text" and getattr(content, "text", None):
                parts.append(str(content.text))
    if parts:
        return "\n\n".join(parts)
    return None


def _extract_resolved_model(response: Any, raw_payload: Any) -> str | None:
    model = getattr(response, "model", None)
    if model:
        return str(model)
    if isinstance(raw_payload, dict) and raw_payload.get("model"):
        return str(raw_payload["model"])
    return None


def _extract_reasoning_tokens(usage: Any, raw_payload: Any) -> int | None:
    if usage is not None:
        details = getattr(usage, "output_tokens_details", None)
        if details is not None:
            value = getattr(details, "reasoning_tokens", None)
            if value is not None:
                return int(value)
    if isinstance(raw_payload, dict):
        usage_payload = raw_payload.get("usage") or {}
        details_payload = usage_payload.get("output_tokens_details") or {}
        value = details_payload.get("reasoning_tokens")
        if value is not None:
            return int(value)
    return None


def _extract_prompt_cache_hit_tokens(usage: Any, raw_payload: Any) -> int | None:
    return extract_usage_int(
        usage,
        raw_payload,
        ("input_tokens_details", "cached_tokens"),
        ("prompt_tokens_details", "cached_tokens"),
    )


def _extract_effective_params(requested_params: dict[str, Any], raw_payload: Any) -> dict[str, Any]:
    effective = dict(requested_params)
    if isinstance(raw_payload, dict):
        for key in ("model", "temperature", "top_p", "reasoning", "service_tier", "truncation"):
            if key in raw_payload:
                effective[key] = raw_payload[key]
    return effective


def _extract_incomplete_reason(raw_payload: Any) -> str | None:
    if isinstance(raw_payload, dict):
        details = raw_payload.get("incomplete_details") or {}
        reason = details.get("reason")
        if reason is not None:
            return str(reason)
    return None
