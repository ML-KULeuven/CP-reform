"""Configuration of one search run, loaded from a JSON file.

A run folder stores this configuration as `config.json`.
"""

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

PROVIDERS = ("openai", "deepseek", "anthropic")
MAX_LLM_REQUEST_TIMEOUT_S = 3600.0
OBSOLETE_SETTINGS = (
    ("selection", "id_fraction"),
    ("selection", "ood_test_count"),
    ("evaluation", "stop_on_invalid_model"),
    ("logging", "dashboard_port"),
)


class RetentionStrategy(StrEnum):
    """Search strategies, with the names the paper uses for them."""

    SAMPLING = "sampling"  # Sampling: no retained attempts
    WALK = "walk"  # Last-k: the last x attempts
    ELITIST = "elitist"  # Top-k: the x fastest valid attempts
    WALK_ELITIST = "walk+elitist"  # Hybrid: the last x and the y fastest
    FULL_HISTORY = "full_history"  # Full-history: every attempt that fits
    PDR = "pdr"  # PDR-k: x fast attempts with different runtime profiles
    PDR_WARMSTART = "pdr_warmstart"  # PDR after 2x iterations without context
    EOH = "eoh"  # EoH with a population of x models
    EOH_FEEDBACK = "eoh_feedback"  # EoH, parents shown with their feedback


def canonicalize_retention_settings(
    strategy: RetentionStrategy | str | None,
    retention_x: int,
    retention_y: int | None = None,
) -> tuple[str, int, int]:
    """Return (strategy, x, y) with the counts the strategy does not use set to 0."""
    name = str(strategy or RetentionStrategy.WALK)
    x = int(retention_x)
    y = 1 if retention_y is None else int(retention_y)
    if name in (RetentionStrategy.SAMPLING, RetentionStrategy.FULL_HISTORY):
        x = y = 0
    elif name != RetentionStrategy.WALK_ELITIST:
        y = 0
    return name, x, y


@dataclass
class ProblemConfig:
    problem_dir: str
    solver_name: str
    experiment_name: str
    max_iterations: int = 10
    llm_run_index: int | None = None  # which repeat of the same configuration
    problem_wall_clock_timeout_s: float | None = None


@dataclass
class LLMConfig:
    provider: str
    model: str
    api_key_env: str
    # Tried in order when the active account runs out of balance.
    backup_api_key_envs: list[str] = field(default_factory=list)
    temperature: float | None = None
    input_cost_per_million: float = 0.0
    cached_input_cost_per_million: float | None = None
    output_cost_per_million: float = 0.0
    max_output_tokens: int | None = None
    context_window_tokens: int | None = None
    output_token_safety_margin: int = 1024
    max_output_token_fraction: float = 1.0
    repair_truncated_missing_code: bool = True
    reasoning_enabled: bool = True
    reasoning_effort: str = "medium"
    max_retries: int = 3
    request_timeout_s: float | None = 120.0


@dataclass
class SelectionConfig:
    instance_pool_path: str | None = None
    split_manifest_path: str | None = None
    split_strategy: str = "stratified_runtime"
    min_baseline_time_s: float = 2.0
    max_baseline_time_s: float | None = None
    bin_count: int = 10
    seed: int = 42
    train_per_bin: int = 1
    val_per_bin: int = 1
    test_per_bin: int = 2


@dataclass
class EvaluationConfig:
    # Cap on a candidate's total training time, relative to the baseline.
    iteration_timeout_multiplier: float = 1.5
    iteration_timeout_cap_s: float | None = 900.0
    per_instance_timeout_s: float = 300.0
    par_timeout_multiplier: float = 2.0  # PAR2 on validation and test
    semantic_check_timeout_s: float = 60.0
    seed: int = 42
    # True: the cap follows the training incumbent. The paper uses False.
    adaptive_capping: bool = True


@dataclass
class ContextConfig:
    retention_strategy: RetentionStrategy | str = RetentionStrategy.WALK
    retention_x: int = 1
    retention_y: int = 0
    keep_invalid_history: bool = True


@dataclass
class LoggingConfig:
    root_dir: str = "reformulation/logs"
    save_prompt_messages: bool = True
    save_rendered_prompts: bool = False
    save_raw_payloads: bool = False
    embed_raw_payload_in_exchange: bool = False
    embed_prompt_messages_in_exchange: bool = False
    save_context_snapshots: bool = False
    save_full_selection_plan: bool = False
    keep_tmp_candidate_modules: bool = False
    run_group_label: str | None = None  # subfolder of the runs, by default the strategy


@dataclass
class ExperimentConfig:
    """All settings of one run."""

    problem: ProblemConfig
    llm: LLMConfig
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        """Normalise the strategy settings and reject values a run cannot use."""
        if self.llm.provider not in PROVIDERS:
            raise ValueError(f"llm.provider must be one of {PROVIDERS}, got {self.llm.provider!r}")
        strategy, x, y = canonicalize_retention_settings(
            self.context.retention_strategy, self.context.retention_x, self.context.retention_y
        )
        self.context.retention_strategy = RetentionStrategy(strategy)
        self.context.retention_x, self.context.retention_y = x, y
        if strategy == RetentionStrategy.WALK_ELITIST:
            if x < 0 or y < 0 or x + y < 1:
                raise ValueError("context.retention_x + context.retention_y must be >= 1 for walk+elitist")
        elif strategy not in (RetentionStrategy.SAMPLING, RetentionStrategy.FULL_HISTORY) and x < 1:
            raise ValueError(f"context.retention_x must be >= 1 for {strategy}")

        if self.selection.split_strategy != "stratified_runtime":
            raise ValueError("selection.split_strategy must be 'stratified_runtime'")
        if min(self.selection.bin_count, self.selection.train_per_bin,
               self.selection.val_per_bin, self.selection.test_per_bin) < 1:
            raise ValueError("selection.bin_count and the per-bin counts must be >= 1")
        if self.problem.max_iterations < 1:
            raise ValueError("problem.max_iterations must be >= 1")
        evaluation = self.evaluation
        if min(evaluation.iteration_timeout_multiplier, evaluation.per_instance_timeout_s,
               evaluation.semantic_check_timeout_s) <= 0:
            raise ValueError("evaluation timeouts and iteration_timeout_multiplier must be > 0")
        if evaluation.iteration_timeout_cap_s is not None and evaluation.iteration_timeout_cap_s <= 0:
            raise ValueError("evaluation.iteration_timeout_cap_s must be > 0 when given")
        if evaluation.par_timeout_multiplier < 1:
            raise ValueError("evaluation.par_timeout_multiplier must be >= 1")


def load_experiment_config(path: Path) -> ExperimentConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    context = dict(payload.get("context", {}))
    if context.get("retention_strategy") == RetentionStrategy.WALK_ELITIST:
        context.setdefault("retention_y", 1)
    sections = {name: dict(payload.get(name, {})) for name in ("selection", "evaluation", "logging")}
    # The config.json of a run of the paper also holds these settings, which this code does not use.
    for name, key in OBSOLETE_SETTINGS:
        sections[name].pop(key, None)
    config = ExperimentConfig(
        problem=ProblemConfig(**payload["problem"]),
        llm=LLMConfig(**payload["llm"]),
        selection=SelectionConfig(**sections["selection"]),
        evaluation=EvaluationConfig(**sections["evaluation"]),
        context=ContextConfig(**context),
        logging=LoggingConfig(**sections["logging"]),
    )
    config.validate()
    return config


def effective_request_timeout_s(config: LLMConfig) -> float | None:
    if config.request_timeout_s is None:
        return None
    return min(float(config.request_timeout_s), MAX_LLM_REQUEST_TIMEOUT_S)
