"""API prices of the LLMs and the cost of a call."""

from .config import LLMConfig
from .types import LLMExchange

# USD per million tokens: (input, cached input, output).
# Cache writes are priced at the input rate. Claude and GPT charge more for
# them (2x for one-hour writes, 1.25x for 30-minute writes).
MODEL_PRICING_USD_PER_MILLION: dict[str, tuple[float, float | None, float]] = {
    "deepseek-v4-flash": (0.14, 0.0028, 0.28),
    "claude-haiku-5-5": (0.10, 0.01, 0.50),  # prompts up to 100K tokens
    "gpt-6-luna": (0.10, 0.01, 0.50),  # prompts up to 272K tokens
}


def pricing_for_model(model: str) -> tuple[float, float | None, float]:
    return MODEL_PRICING_USD_PER_MILLION.get(model, (0.0, None, 0.0))


def compute_llm_exchange_cost_usd(exchange: LLMExchange, llm_config: LLMConfig) -> float:
    """Cost of one call. Cached prompt tokens are charged at the cached-input price."""
    prompt = max(0, int(exchange.prompt_tokens or 0))
    completion = int(exchange.completion_tokens or 0)
    input_price = float(llm_config.input_cost_per_million)
    cached_price = llm_config.cached_input_cost_per_million
    cached_price = input_price if cached_price is None else float(cached_price)
    if exchange.prompt_cache_hit_tokens is None:
        cached, uncached = 0, prompt
    else:
        cached = max(0, int(exchange.prompt_cache_hit_tokens))
        if exchange.prompt_cache_miss_tokens is None:
            uncached = max(0, prompt - cached)
        else:
            uncached = max(0, int(exchange.prompt_cache_miss_tokens))
    output_price = float(llm_config.output_cost_per_million)
    return (uncached * input_price + cached * cached_price + completion * output_price) / 1_000_000.0
