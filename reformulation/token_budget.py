"""Estimate prompt size and set the output-token limit of an LLM call."""

from dataclasses import asdict, dataclass
from math import ceil, floor

from .config import LLMConfig

DEFAULT_MAX_OUTPUT_TOKENS = 32000
CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class TokenBudget:
    input_tokens_estimate: int
    input_token_estimator: str
    context_window_tokens: int | None
    output_token_safety_margin: int
    max_output_token_fraction: float
    configured_max_output_tokens: int | None
    effective_max_output_tokens: int
    remaining_context_tokens: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_token_budget(messages: list[dict[str, str]], config: LLMConfig) -> TokenBudget:
    """The output limit: the configured one, lowered to what the context window leaves free."""
    input_estimate, estimator = estimate_message_tokens(messages, config.model)
    configured_cap = int(config.max_output_tokens) if config.max_output_tokens is not None else None
    margin = int(config.output_token_safety_margin)
    if config.context_window_tokens is None:
        remaining = None
        effective = configured_cap or DEFAULT_MAX_OUTPUT_TOKENS
    else:
        remaining = int(config.context_window_tokens) - input_estimate - margin
        if remaining < 1:
            raise ValueError(
                "LLM input is too large for configured context window after safety margin: "
                f"context_window_tokens={config.context_window_tokens}, "
                f"input_tokens_estimate={input_estimate}, output_token_safety_margin={margin}"
            )
        effective = max(1, floor(remaining * float(config.max_output_token_fraction)))
        if configured_cap is not None:
            effective = min(configured_cap, effective)
    return TokenBudget(
        input_tokens_estimate=input_estimate,
        input_token_estimator=estimator,
        context_window_tokens=None if config.context_window_tokens is None else int(config.context_window_tokens),
        output_token_safety_margin=margin,
        max_output_token_fraction=float(config.max_output_token_fraction),
        configured_max_output_tokens=configured_cap,
        effective_max_output_tokens=effective,
        remaining_context_tokens=remaining,
    )


def estimate_message_tokens(messages: list[dict[str, str]], model: str) -> tuple[int, str]:
    """Return (token estimate, estimator name), counting four characters per token."""
    text = "\n\n".join(f"{message.get('role', '')}\n{message.get('content', '')}" for message in messages)
    message_overhead = 4 * len(messages) + 2
    token_count = ceil(len(text) / CHARS_PER_TOKEN)
    return token_count + message_overhead, f"chars_per_token:{CHARS_PER_TOKEN}"
