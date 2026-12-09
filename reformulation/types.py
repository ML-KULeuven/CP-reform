"""Records passed between the steps of a search and written to the run folder.

The field names are the JSON keys of the run folder, so they stay as they are.
Each instance is solved once; the `repeat`, `mean` and `std` names date from a
design with repeated solves.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LLMExchange:
    """One call to the LLM: the request settings, the answer and the token usage."""

    provider: str
    model: str
    messages: list[dict[str, str]]
    content: str
    reasoning: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    requested_params: dict[str, Any]
    effective_params: dict[str, Any]
    resolved_model: str | None = None
    reasoning_requested: bool | None = None
    reasoning_tokens: int | None = None
    prompt_cache_hit_tokens: int | None = None
    prompt_cache_miss_tokens: int | None = None
    provider_incomplete_reason: str | None = None
    latency_s: float | None = None
    token_budget: dict[str, Any] = field(default_factory=dict)
    raw_payload: Any = None


@dataclass
class CandidateAnswer:
    """An LLM answer after parsing. `model_id` is a hash of the code block."""

    parse_status: str  # "ok", "missing_code_block" or "syntax_error"
    final_text: str
    reasoning_text: str | None
    reasoning_source: str
    code_block: str | None
    model_id: str
    parse_error: str | None = None


@dataclass
class InstanceRecord:
    instance_id: str
    source_entry_name: str
    baseline_time_s: float
    payload: dict[str, Any]  # the data passed to build_model
    raw_row: dict[str, Any]  # the full row of the instance pool
    selection_bin_index: int | None = None


@dataclass
class SelectionPlan:
    """The train, validation and test instances of one problem."""

    train_instances: list[InstanceRecord]
    val_instances: list[InstanceRecord]
    test_instances: list[InstanceRecord]
    unassigned_instances: list[InstanceRecord]  # eligible, in no split
    requested_train_count: int
    actual_train_count: int
    actual_val_count: int
    actual_test_count: int
    total_available_instances: int  # eligible instances
    raw_total_available_instances: int  # the whole pool
    min_baseline_time_s: float
    max_baseline_time_s: float | None
    split_strategy: str
    selection_seed: int
    # Every bin gave its instances; for a manifest, its audit passed.
    supports_full_pairing: bool
    # Size of the binned pool; 0 for a split read from a manifest.
    id_region_count: int = 0


@dataclass
class InstanceEvalResult:
    instance_id: str
    mean_time_s: float | None
    std_time_s: float
    repeat_times_s: list[float]
    solved_repeats: int
    timeout_repeats: int
    # "valid", "timeout_instance", "timeout_budget", "invalid_unsat",
    # "invalid_error", "invalid_semantic" or "not_evaluated"
    validity_label: str
    error_label: str | None = None


@dataclass
class EvaluationSummary:
    """Result of evaluating one model on a set of instances."""

    valid: bool  # no wrong answer, false UNSAT or error
    completed: bool  # valid and every instance solved in time
    capped_by_timeout: bool  # stopped at the cap on total time
    validity_label: str
    total_time_s: float | None
    mean_instance_time_s: float | None
    std_total_time_s: float
    solved_instances: int
    total_instances: int
    timeout_instances: int
    unsat_instances: int
    error_instances: int
    semantic_invalid_instances: int
    iteration_timeout_s: float | None
    per_instance: list[InstanceEvalResult] = field(default_factory=list)
    stop_reason: str | None = None
    timeout_score_multiplier: float = 1.0


@dataclass
class HistoryItem:
    """One attempt of the search: the answer and its training evaluation."""

    card_id: str
    iteration: int
    model_id: str
    validity_label: str
    runtime_summary: dict[str, Any]
    answer_text: str
    reasoning_text: str | None
    candidate_code_path: str | None
    error_label: str | None
    exchange_path: str | None = None
    candidate_path: str | None = None
    evaluation_summary: EvaluationSummary | None = None
    parse_status: str | None = None
    parse_error: str | None = None

    @property
    def is_valid_candidate(self) -> bool:
        """Solution-valid on the training instances, with a measured total runtime."""
        evaluation = self.evaluation_summary
        return (
            evaluation is not None
            and evaluation.valid
            and evaluation.completed
            and evaluation.total_time_s is not None
        )


@dataclass
class Incumbent:
    """A model that was the fastest solution-valid one on the training instances when it was found."""

    iteration: int
    model_id: str
    code: str
    train_total_time_s: float

    @property
    def card_id(self) -> str:
        return f"iter_{self.iteration:03d}_{self.model_id}"


@dataclass
class ManagedContext:
    """The attempts a strategy retains for the next prompt."""

    retention_strategy: str
    rendered_text: str
    card_ids: list[str]
    selected_items: list[HistoryItem] = field(default_factory=list)
    # Set when the prompt is built: full_history drops the oldest attempts
    # that do not fit the prompt budget.
    prompt_card_ids: list[str] = field(default_factory=list)
    dropped_card_ids: list[str] = field(default_factory=list)
    # EoH operator of the next prompt (e1, e2, m1, m2); None for the default task.
    task_operator: str | None = None


@dataclass
class ProblemAssets:
    problem_dir: Path
    baseline_model_path: Path
    baseline_model_code: str
    instance_pool_path: Path
