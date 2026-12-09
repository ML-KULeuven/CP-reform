"""Ask the LLM for a candidate model (line 5 of Algorithm 1 in the paper).

A failed call is retried. An answer that was cut off at the output limit
before it gave a model gets one repair call without reasoning.
"""

import logging
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path

from .artifacts import RunArtifacts
from .config import ExperimentConfig, LLMConfig, effective_request_timeout_s
from .parsing import compose_recovered_answer, parse_answer
from .prompting import build_code_recovery_messages
from .providers.base import LLMProvider
from .types import CandidateAnswer, LLMExchange

log = logging.getLogger(__name__)

MAX_CONSECUTIVE_LLM_CALL_ERRORS = 3
LLM_CALL_ERROR_RETRY_DELAY_S = 10.0
TRUNCATED_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens", "incomplete"}


@dataclass
class LLMResult:
    answer: CandidateAnswer
    exchange: LLMExchange
    exchange_paths: dict[str, Path | None]
    attempts: int
    parse_latency_s: float
    # The repair call, when the first answer was truncated.
    recovery_attempted: bool = False
    repair_exchange: LLMExchange | None = None
    repair_prompt_paths: dict[str, str] = field(default_factory=lambda: {"messages_path": "", "rendered_path": ""})
    repair_exchange_paths: dict[str, Path | None] = field(
        default_factory=lambda: {"exchange_path": None, "raw_path": None}
    )
    repair_error_label: str | None = None


def ask_llm(
    provider: LLMProvider,
    messages: list[dict[str, str]],
    config: ExperimentConfig,
    artifacts: RunArtifacts,
    iteration: int,
) -> LLMResult | None:
    """Call the LLM and parse its answer. Returns None when every attempt failed."""
    exchange = None
    for attempt in range(1, MAX_CONSECUTIVE_LLM_CALL_ERRORS + 1):
        try:
            exchange = provider.generate(messages, config.llm)
            break
        except Exception as exc:
            log.warning("iteration %d: LLM call attempt %d failed: %s: %s", iteration, attempt, type(exc).__name__, exc)
            artifacts.save_llm_exchange(
                iteration, _error_exchange(config.llm, messages, exc), suffix=f"call_error_{attempt:02d}"
            )
            if attempt < MAX_CONSECUTIVE_LLM_CALL_ERRORS:
                time.sleep(LLM_CALL_ERROR_RETRY_DELAY_S)
    if exchange is None:
        return None

    exchange_paths = artifacts.save_llm_exchange(iteration, exchange)
    parse_started = time.perf_counter()
    answer = parse_answer(exchange)
    result = LLMResult(answer, exchange, exchange_paths, attempt, time.perf_counter() - parse_started)
    if _was_truncated_before_model(config.llm, answer, exchange):
        _repair_truncated_answer(provider, messages, config, artifacts, iteration, result)
    return result


def _was_truncated_before_model(llm_config: LLMConfig, answer: CandidateAnswer, exchange: LLMExchange) -> bool:
    if not llm_config.repair_truncated_missing_code or answer.parse_status != "missing_code_block":
        return False
    incomplete_reason = str(exchange.provider_incomplete_reason or "").strip().lower()
    if incomplete_reason in ("max_output_tokens", "length", "max_tokens"):
        return True
    if truncated_finish_reason(exchange.finish_reason):
        return True
    output_limit = (exchange.token_budget or {}).get("effective_max_output_tokens")
    if output_limit is not None and exchange.completion_tokens is not None:
        return int(exchange.completion_tokens) >= int(output_limit)
    return False


def truncated_finish_reason(finish_reason: str | None) -> str | None:
    """The finish reason in lower case if it says the output limit was reached."""
    normalized = str(finish_reason or "").strip().lower()
    return normalized if normalized in TRUNCATED_FINISH_REASONS else None


def _repair_truncated_answer(provider, messages, config, artifacts, iteration, result: LLMResult) -> None:
    """Ask once more for the model only, with reasoning off, and update `result`."""
    result.recovery_attempted = True
    recovery_messages, rendered = build_code_recovery_messages(messages, result.answer)
    result.repair_prompt_paths = artifacts.save_prompt(iteration, recovery_messages, rendered, suffix="recovery")
    repair_config = replace(config.llm, reasoning_enabled=False)
    try:
        result.repair_exchange = provider.generate(recovery_messages, repair_config)
    except Exception as exc:
        log.warning("iteration %d: repair call failed: %s: %s", iteration, type(exc).__name__, exc)
        result.repair_exchange = _error_exchange(repair_config, recovery_messages, exc)
        result.repair_error_label = result.repair_exchange.provider_incomplete_reason
        result.repair_exchange_paths = artifacts.save_llm_exchange(
            iteration, result.repair_exchange, suffix="repair_exchange"
        )
        return
    result.repair_exchange_paths = artifacts.save_llm_exchange(
        iteration, result.repair_exchange, suffix="repair_exchange"
    )
    parse_started = time.perf_counter()
    repair_answer = parse_answer(result.repair_exchange)
    result.parse_latency_s += time.perf_counter() - parse_started
    if repair_answer.parse_status == "ok" and repair_answer.code_block:
        result.answer = compose_recovered_answer(result.answer, repair_answer)
    else:
        result.answer = repair_answer


def _error_exchange(llm_config: LLMConfig, messages: list[dict[str, str]], exc: Exception) -> LLMExchange:
    """A record of a failed call, stored in the run folder like an answer.

    Must be called while the exception is being handled, for the traceback.
    """
    is_timeout = "timeout" in str(exc).lower() or type(exc).__name__.lower().endswith("timeouterror")
    error_label = "llm_call_timeout" if is_timeout else "llm_call_error"
    requested_params = {
        "model": llm_config.model,
        "reasoning_enabled": bool(llm_config.reasoning_enabled),
        "max_output_tokens": llm_config.max_output_tokens,
    }
    timeout_s = effective_request_timeout_s(llm_config)
    if timeout_s is not None:
        requested_params["timeout"] = timeout_s
    if llm_config.reasoning_enabled:
        requested_params["reasoning_effort"] = llm_config.reasoning_effort
    return LLMExchange(
        provider=str(llm_config.provider),
        model=llm_config.model,
        messages=messages,
        content="",
        reasoning=None,
        finish_reason="error",
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        requested_params=requested_params,
        effective_params=dict(requested_params),
        reasoning_requested=bool(llm_config.reasoning_enabled),
        provider_incomplete_reason=error_label,
        raw_payload={
            "error_type": error_label,
            "error_message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        },
    )
