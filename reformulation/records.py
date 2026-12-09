"""Build the records of a search: history entries, iteration rows and the run summary.

`train_summary.json` holds one row per iteration. The analysis scripts read
these rows, so the keys stay as they are.
"""

from typing import Any

from .artifacts import RunArtifacts
from .config import ExperimentConfig
from .cost import compute_llm_exchange_cost_usd
from .llm_call import LLMResult, truncated_finish_reason
from .parsing import VISIBLE_REASONING_SOURCES, compose_answer_text
from .types import CandidateAnswer, EvaluationSummary, HistoryItem, Incumbent, ManagedContext
from .utils import relative_to_repo


def build_history_item(
    iteration: int,
    answer: CandidateAnswer,
    evaluation: EvaluationSummary | None,
    candidate_paths: dict[str, Any],
    exchange_path: Any,
) -> HistoryItem:
    """The history entry h_t = (rationale, model, evaluation) of one attempt."""
    if answer.parse_status != "ok":
        validity_label = answer.parse_status
    else:
        validity_label = evaluation.validity_label if evaluation else "invalid_error"
    code_path = candidate_paths["candidate_code_path"]
    return HistoryItem(
        card_id=f"iter_{iteration:03d}_{answer.model_id}",
        iteration=iteration,
        model_id=answer.model_id,
        validity_label=validity_label,
        runtime_summary={
            "total_time_s": evaluation.total_time_s if evaluation else None,
            "mean_instance_time_s": evaluation.mean_instance_time_s if evaluation else None,
            "std_total_time_s": evaluation.std_total_time_s if evaluation else 0.0,
            "solved_instances": evaluation.solved_instances if evaluation else 0,
            "total_instances": evaluation.total_instances if evaluation else 0,
            "timeout_instances": evaluation.timeout_instances if evaluation else 0,
            "completed": evaluation.completed if evaluation else False,
            "capped_by_timeout": evaluation.capped_by_timeout if evaluation else False,
            "iteration_timeout_s": evaluation.iteration_timeout_s if evaluation else None,
            "timeout_score_multiplier": evaluation.timeout_score_multiplier if evaluation else 1.0,
        },
        answer_text=compose_answer_text(answer),
        reasoning_text=answer.reasoning_text,
        candidate_code_path=str(code_path) if code_path else None,
        error_label=answer.parse_error or (evaluation.stop_reason if evaluation else None),
        exchange_path=str(exchange_path),
        candidate_path=str(candidate_paths["metadata_path"]),
        evaluation_summary=evaluation,
        parse_status=answer.parse_status,
        parse_error=answer.parse_error,
    )


def _sum_present(*values):
    present = [value for value in values if value is not None]
    return sum(present) if present else None


def iteration_record(
    *,
    iteration: int,
    llm: LLMResult,
    item: HistoryItem,
    evaluation: EvaluationSummary | None,
    evaluation_latency_s: float | None,
    iteration_wall_time_s: float,
    time_cap_s: float,
    next_time_cap_s: float,
    became_incumbent: bool,
    incumbent: Incumbent | None,
    prompt_context: ManagedContext,
    next_context: ManagedContext,
    prompt_paths: dict[str, str],
    candidate_paths: dict[str, Any],
    evaluation_paths: dict[str, str],
    context_paths: dict[str, str],
    config: ExperimentConfig,
    artifacts: RunArtifacts,
) -> dict[str, Any]:
    """One row of `train_summary.json`. Token counts and cost include the repair call."""
    answer, exchange, repair = llm.answer, llm.exchange, llm.repair_exchange
    cost = compute_llm_exchange_cost_usd(exchange, config.llm)
    if repair is not None:
        cost += compute_llm_exchange_cost_usd(repair, config.llm)
    relative = artifacts.run_relative

    def total(name: str):
        return _sum_present(getattr(exchange, name), getattr(repair, name) if repair else None)

    return {
        "iteration": iteration,
        "model_id": answer.model_id,
        "card_id": item.card_id,
        "parse_status": answer.parse_status,
        "validity_label": item.validity_label,
        "completed": evaluation.completed if evaluation else False,
        "capped_by_timeout": evaluation.capped_by_timeout if evaluation else False,
        "total_time_s": evaluation.total_time_s if evaluation else None,
        "mean_instance_time_s": evaluation.mean_instance_time_s if evaluation else None,
        "std_total_time_s": evaluation.std_total_time_s if evaluation else 0.0,
        "solved_instances": evaluation.solved_instances if evaluation else 0,
        "timeout_instances": evaluation.timeout_instances if evaluation else 0,
        "train_iteration_timeout_s": time_cap_s,
        "became_train_incumbent": became_incumbent,
        "train_incumbent_iteration": incumbent.iteration if incumbent else None,
        "train_incumbent_model_id": incumbent.model_id if incumbent else None,
        "train_incumbent_total_time_s": incumbent.train_total_time_s if incumbent else None,
        "next_train_iteration_timeout_s": next_time_cap_s,
        "error_label": llm.repair_error_label or item.error_label,
        "llm_call_attempts": llm.attempts,
        "llm_latency_s": total("latency_s"),
        "parse_latency_s": llm.parse_latency_s,
        "evaluation_latency_s": evaluation_latency_s,
        "iteration_wall_time_s": iteration_wall_time_s,
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "total_tokens": total("total_tokens"),
        "reasoning_tokens": total("reasoning_tokens"),
        "prompt_cache_hit_tokens": total("prompt_cache_hit_tokens"),
        "prompt_cache_miss_tokens": total("prompt_cache_miss_tokens"),
        "llm_cost_usd": cost,
        "prompt_context_card_ids": list(prompt_context.prompt_card_ids),
        "prompt_context_dropped_card_ids": list(prompt_context.dropped_card_ids),
        "retention_operator": prompt_context.task_operator,
        "reasoning_requested": exchange.reasoning_requested,
        "reasoning_returned": bool(exchange.reasoning or (repair and repair.reasoning)),
        "reasoning_source": answer.reasoning_source,
        "visible_reasoning_trace": answer.reasoning_source in VISIBLE_REASONING_SOURCES,
        "resolved_model": (repair.resolved_model if repair else None) or exchange.resolved_model,
        "provider_finish_reason": repair.finish_reason if repair else exchange.finish_reason,
        "provider_incomplete_reason": (
            exchange.provider_incomplete_reason
            or truncated_finish_reason(exchange.finish_reason)
            or (repair.provider_incomplete_reason if repair else None)
            or (truncated_finish_reason(repair.finish_reason) if repair else None)
        ),
        "primary_provider_finish_reason": exchange.finish_reason,
        "primary_provider_incomplete_reason": exchange.provider_incomplete_reason,
        "code_recovery_attempted": llm.recovery_attempted,
        "code_recovery_succeeded": bool(llm.recovery_attempted and answer.parse_status == "ok" and answer.code_block),
        "repair_provider_finish_reason": repair.finish_reason if repair else None,
        "repair_provider_incomplete_reason": repair.provider_incomplete_reason if repair else None,
        "primary_prompt_tokens": exchange.prompt_tokens,
        "primary_completion_tokens": exchange.completion_tokens,
        "primary_prompt_cache_hit_tokens": exchange.prompt_cache_hit_tokens,
        "primary_prompt_cache_miss_tokens": exchange.prompt_cache_miss_tokens,
        "repair_prompt_tokens": repair.prompt_tokens if repair else None,
        "repair_completion_tokens": repair.completion_tokens if repair else None,
        "repair_prompt_cache_hit_tokens": repair.prompt_cache_hit_tokens if repair else None,
        "repair_prompt_cache_miss_tokens": repair.prompt_cache_miss_tokens if repair else None,
        "prompt_messages_path": prompt_paths["messages_path"],
        "prompt_rendered_path": prompt_paths["rendered_path"],
        "exchange_path": relative(llm.exchange_paths["exchange_path"]),
        "exchange_raw_path": relative(llm.exchange_paths["raw_path"]),
        "repair_prompt_messages_path": llm.repair_prompt_paths["messages_path"],
        "repair_prompt_rendered_path": llm.repair_prompt_paths["rendered_path"],
        "repair_exchange_path": relative(llm.repair_exchange_paths["exchange_path"]),
        "repair_exchange_raw_path": relative(llm.repair_exchange_paths["raw_path"]),
        "candidate_metadata_path": relative(candidate_paths["metadata_path"]),
        "candidate_code_path": relative(candidate_paths["candidate_code_path"]),
        "evaluation_summary_path": evaluation_paths["summary_path"],
        "evaluation_instances_path": evaluation_paths["instances_path"],
        "history_path": context_paths["history_path"],
        "managed_context_path": context_paths["managed_context_path"],
        "managed_context_card_ids": list(next_context.card_ids),
    }


def build_train_summary(
    *,
    config: ExperimentConfig,
    problem_name: str,
    baseline_summary: dict[str, Any],
    selection_paths: dict[str, str],
    test_reference: dict[str, Any],
    rows: list[dict[str, Any]],
    best_item: HistoryItem | None,
    incumbent: Incumbent | None,
    cap_reference_total_s: float,
    time_cap_s: float,
    stopped_early_reason: str | None,
    artifacts: RunArtifacts,
) -> dict[str, Any]:
    """The content of `train_summary.json` before the validation and test results are added."""

    def total(key: str, zero: int | float = 0):
        return sum((row.get(key) or zero) for row in rows)

    def count(key: str) -> int:
        return sum(1 for row in rows if row.get(key))

    return {
        "experiment_name": config.problem.experiment_name,
        "problem_name": problem_name,
        "solver_name": config.problem.solver_name,
        "provider": str(config.llm.provider),
        "model": config.llm.model,
        "run_group_label": config.logging.run_group_label,
        "retention_strategy": str(config.context.retention_strategy),
        "retention_x": int(config.context.retention_x),
        "retention_y": int(config.context.retention_y),
        "baseline_summary": baseline_summary,
        "selection_paths": selection_paths,
        "test_phase_baseline": test_reference,
        "iterations": rows,
        "best_valid_card_id": best_item.card_id if best_item else None,
        "best_valid_iteration": best_item.iteration if best_item else None,
        "best_valid_total_time_s": best_item.evaluation_summary.total_time_s if best_item else None,
        "train_incumbent_iteration": incumbent.iteration if incumbent else None,
        "train_incumbent_model_id": incumbent.model_id if incumbent else None,
        "train_incumbent_total_time_s": incumbent.train_total_time_s if incumbent else None,
        "adaptive_cap_reference_total_time_s": cap_reference_total_s,
        "final_train_iteration_timeout_s": time_cap_s,
        "stopped_early_reason": stopped_early_reason,
        "iteration_aggregates": {
            "total_llm_latency_s": total("llm_latency_s", 0.0),
            "total_parse_latency_s": total("parse_latency_s", 0.0),
            "total_evaluation_latency_s": total("evaluation_latency_s", 0.0),
            "total_iteration_wall_time_s": total("iteration_wall_time_s", 0.0),
            "total_prompt_tokens": total("prompt_tokens"),
            "total_completion_tokens": total("completion_tokens"),
            "total_tokens": total("total_tokens"),
            "total_reasoning_tokens": total("reasoning_tokens"),
            "total_prompt_cache_hit_tokens": total("prompt_cache_hit_tokens"),
            "total_prompt_cache_miss_tokens": total("prompt_cache_miss_tokens"),
            "total_llm_cost_usd": total("llm_cost_usd", 0.0),
            "iterations_with_reasoning_requested": count("reasoning_requested"),
            "iterations_with_reasoning_returned": count("reasoning_returned"),
            "iterations_with_incomplete_provider_response": count("provider_incomplete_reason"),
        },
        "llm_pricing": {
            "input_cost_per_million": float(config.llm.input_cost_per_million),
            "cached_input_cost_per_million": (
                None
                if config.llm.cached_input_cost_per_million is None
                else float(config.llm.cached_input_cost_per_million)
            ),
            "output_cost_per_million": float(config.llm.output_cost_per_million),
        },
        "run_dir": str(artifacts.run_dir),
        "run_dir_relative": relative_to_repo(artifacts.run_dir),
    }
