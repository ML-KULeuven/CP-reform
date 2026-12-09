import time
from typing import Any

from ..config import LLMConfig, effective_request_timeout_s
from ..token_budget import resolve_token_budget
from ..types import LLMExchange
from .common import retry_call, to_raw_payload

# Claude stop reasons in the Chat Completions names the run loop checks.
_STOP_REASONS = {"end_turn": "stop", "max_tokens": "length"}
# One-hour prompt cache: iterations are minutes apart (each waits for the
# candidate's solves), often past the 5-minute default lifetime.
_CACHE_CONTROL = {"type": "ephemeral", "ttl": "1h"}


class AnthropicMessagesProvider:
    """Claude through the Messages API, streamed, with adaptive thinking.

    `output_config.effort` sets the reasoning effort, the thinking summary is
    kept as the reasoning text, and no temperature is sent (current Claude
    models reject non-default values).
    Cache breakpoints sit on the system prompt, the first turn and the turn
    before the task, so the fixed prefix and an unchanged history are read
    from cache.
    """

    def __init__(self, api_key: str | None):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key)

    def generate(self, messages: list[dict[str, str]], config: LLMConfig) -> LLMExchange:
        timeout_s = effective_request_timeout_s(config)
        token_budget = resolve_token_budget(messages, config)
        system, turns = _to_messages_api(messages)
        params: dict[str, Any] = {
            "model": config.model,
            "max_tokens": token_budget.effective_max_output_tokens,
            "thinking": {"type": "adaptive", "display": "summarized"},
        }
        if config.reasoning_enabled and config.reasoning_effort:
            params["output_config"] = {"effort": config.reasoning_effort}
        if timeout_s is not None:
            params["timeout"] = timeout_s
        request: dict[str, Any] = {**params, "messages": turns}
        if system:
            request["system"] = [{"type": "text", "text": system, "cache_control": _CACHE_CONTROL}]

        def create():
            with self.client.messages.stream(**request) as stream:
                return stream.get_final_message()

        started_at = time.perf_counter()
        response = retry_call(create, config.max_retries, overall_timeout_s=timeout_s)
        latency_s = time.perf_counter() - started_at

        blocks = getattr(response, "content", None) or []
        content = "".join(block.text for block in blocks if getattr(block, "type", None) == "text")
        thinking = "\n\n".join(
            block.thinking for block in blocks if getattr(block, "type", None) == "thinking" and block.thinking
        )
        usage = getattr(response, "usage", None)
        uncached = _usage_int(usage, "input_tokens")  # tokens after the last cache breakpoint
        cache_read = _usage_int(usage, "cache_read_input_tokens")
        cache_write = _usage_int(usage, "cache_creation_input_tokens")
        prompt_tokens = None
        if uncached is not None:
            prompt_tokens = uncached + (cache_read or 0) + (cache_write or 0)
        completion_tokens = _usage_int(usage, "output_tokens")  # thinking included
        total_tokens = None
        if prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens
        stop_reason = getattr(response, "stop_reason", None)
        return LLMExchange(
            provider="anthropic",
            model=config.model,
            messages=messages,
            content=content,
            reasoning=thinking or None,
            finish_reason=_STOP_REASONS.get(stop_reason, stop_reason),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            requested_params=dict(params),
            effective_params=dict(params),
            resolved_model=getattr(response, "model", None),
            reasoning_requested=bool(config.reasoning_enabled),
            reasoning_tokens=_usage_int(getattr(usage, "output_tokens_details", None), "thinking_tokens"),
            prompt_cache_hit_tokens=cache_read,
            # Cache writes are billed above the input rate; they count as misses here.
            prompt_cache_miss_tokens=None if uncached is None else uncached + (cache_write or 0),
            provider_incomplete_reason=None,
            latency_s=latency_s,
            token_budget=token_budget.to_dict(),
            raw_payload=to_raw_payload(response),
        )


def _to_messages_api(messages: list[dict[str, str]]) -> tuple[str, list[dict[str, Any]]]:
    """Split off the system prompt and add cache breakpoints to the turns."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns: list[dict[str, Any]] = []
    for message in messages:
        if message["role"] == "system":
            continue
        if turns and turns[-1]["role"] == message["role"]:
            turns[-1]["content"] += "\n\n" + message["content"]
        else:
            turns.append({"role": message["role"], "content": message["content"]})
    for index in {0, len(turns) - 2} & set(range(len(turns))):
        turns[index]["content"] = [
            {"type": "text", "text": turns[index]["content"], "cache_control": _CACHE_CONTROL}
        ]
    return system, turns


def _usage_int(usage: Any, name: str) -> int | None:
    value = getattr(usage, name, None) if usage is not None else None
    return None if value is None else int(value)
