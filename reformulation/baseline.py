"""Measure the baseline model on a set of instances (line 1 of Algorithm 1 in the paper).

The baseline is solved on the training, validation and test instances at the
start of every run, on the machine of the run. Speedups are relative to these
runtimes, and the training runtimes are shown in the prompt.
"""

from dataclasses import asdict, dataclass, replace
from typing import Any

from .artifacts import RunArtifacts
from .config import EvaluationConfig, ExperimentConfig
from .evaluation import Evaluator
from .types import EvaluationSummary, InstanceRecord, SelectionPlan


@dataclass
class BaselineReference:
    # The instances the baseline solved in time, with `baseline_time_s` set to
    # the runtime measured in this run.
    instances: list[InstanceRecord]
    evaluation: EvaluationSummary  # the baseline on those instances
    summary: dict[str, Any]  # the record stored in baseline_summary.json


def training_time_cap(baseline_total_s: float, evaluation_cfg: EvaluationConfig) -> float:
    """Cap on a candidate's total training time: C_B = max(T_B, min(1.5 T_B, 900)) in the paper."""
    cap = baseline_total_s * float(evaluation_cfg.iteration_timeout_multiplier)
    if evaluation_cfg.iteration_timeout_cap_s is not None:
        cap = min(cap, max(float(evaluation_cfg.iteration_timeout_cap_s), baseline_total_s))
    return max(cap, 1e-6)


def measure_baseline(
    split: str,
    instances: list[InstanceRecord],
    baseline_code: str,
    evaluator: Evaluator,
    config: ExperimentConfig,
    artifacts: RunArtifacts,
) -> BaselineReference:
    """Solve the baseline on one split ("train", "val" or "test").

    Instances the baseline does not solve within the per-instance timeout have
    no reference time, so they are left out of the run.
    """
    penalty = 1.0 if split == "train" else float(config.evaluation.par_timeout_multiplier)
    measured = evaluator.evaluate(
        baseline_code, instances, config.evaluation, iteration_timeout_s=None, timeout_score_multiplier=penalty
    )
    paths = artifacts.save_evaluation(f"baseline_{split}_reference", measured)
    instances, evaluation, dropped_ids = _drop_unsolved_instances(instances, measured)
    if not instances:
        raise RuntimeError(f"The baseline solved none of the {split} instances; the run cannot measure speedup.")

    summary = {
        "phase": split,
        "validity_label": evaluation.validity_label,
        "completed": evaluation.completed,
        "capped_by_timeout": evaluation.capped_by_timeout,
        "total_time_s": evaluation.total_time_s,
        "mean_instance_time_s": evaluation.mean_instance_time_s,
        "std_total_time_s": evaluation.std_total_time_s,
        "solved_instances": evaluation.solved_instances,
        "total_instances": evaluation.total_instances,
        "timeout_instances": evaluation.timeout_instances,
        "timeout_score_multiplier": evaluation.timeout_score_multiplier,
        "candidate_iteration_timeout_s": (
            training_time_cap(float(evaluation.total_time_s), config.evaluation) if split == "train" else None
        ),
        "iteration_timeout_multiplier": float(config.evaluation.iteration_timeout_multiplier),
        "iteration_timeout_cap_s": config.evaluation.iteration_timeout_cap_s,
        "dropped_instance_ids": dropped_ids,
        "summary_path": paths["summary_path"],
        "instances_path": paths["instances_path"],
        "per_instance": [asdict(result) for result in evaluation.per_instance],
        "selected_instances": [selected_instance_record(item) for item in instances],
    }
    measured_times = {result.instance_id: result.mean_time_s for result in evaluation.per_instance}
    instances = [replace(item, baseline_time_s=float(measured_times[item.instance_id])) for item in instances]
    return BaselineReference(instances, evaluation, summary)


def _drop_unsolved_instances(
    instances: list[InstanceRecord], evaluation: EvaluationSummary
) -> tuple[list[InstanceRecord], EvaluationSummary, list[str]]:
    dropped = [
        result.instance_id
        for result in evaluation.per_instance
        if result.mean_time_s is None
        or result.solved_repeats <= 0
        or result.timeout_repeats > 0
        or result.validity_label != "valid"
    ]
    if not dropped:
        return instances, evaluation, []
    kept = [result for result in evaluation.per_instance if result.instance_id not in dropped]
    total_time = sum(float(result.mean_time_s) for result in kept)
    evaluation = replace(
        evaluation,
        valid=True,
        completed=True,
        capped_by_timeout=False,
        validity_label="valid",
        total_time_s=total_time,
        mean_instance_time_s=total_time / len(kept) if kept else None,
        solved_instances=len(kept),
        total_instances=len(kept),
        timeout_instances=0,
        unsat_instances=0,
        error_instances=0,
        semantic_invalid_instances=0,
        per_instance=kept,
        stop_reason=None,
    )
    return [item for item in instances if item.instance_id not in dropped], evaluation, dropped


def selected_instance_record(item: InstanceRecord) -> dict[str, Any]:
    return {
        "instance_id": item.instance_id,
        "source_entry_name": item.source_entry_name,
        "harvested_baseline_time_s": item.baseline_time_s,
        "selection_bin_index": item.selection_bin_index,
    }


def build_baseline_summary(
    config: ExperimentConfig,
    plan: SelectionPlan,
    train: BaselineReference,
    test: BaselineReference,
) -> dict[str, Any]:
    """The content of baseline_summary.json.

    The validation instances are listed as selected, before the baseline is
    measured on them. The train and test lists hold the instances the baseline
    solved.
    """
    return {
        "train_total_time_s": train.summary["total_time_s"],
        "train_mean_instance_time_s": train.summary["mean_instance_time_s"],
        "iteration_timeout_s": train.summary["candidate_iteration_timeout_s"],
        "iteration_timeout_multiplier": float(config.evaluation.iteration_timeout_multiplier),
        "iteration_timeout_cap_s": config.evaluation.iteration_timeout_cap_s,
        "per_instance_timeout_s": float(config.evaluation.per_instance_timeout_s),
        "par_timeout_multiplier": float(config.evaluation.par_timeout_multiplier),
        "selection": {
            "requested_train_count": plan.requested_train_count,
            "actual_train_count": len(train.instances),
            "actual_val_count": plan.actual_val_count,
            "actual_test_count": len(test.instances),
            "filtered_available_instances": plan.total_available_instances,
            "raw_total_available_instances": plan.raw_total_available_instances,
            "min_baseline_time_s": plan.min_baseline_time_s,
            "max_baseline_time_s": plan.max_baseline_time_s,
            "split_strategy": plan.split_strategy,
            "selection_seed": plan.selection_seed,
            "id_region_count": plan.id_region_count,
            "supports_full_pairing": plan.supports_full_pairing,
        },
        "train_reference": train.summary,
        "test_reference": test.summary,
        "selected_train_instances": train.summary["selected_instances"],
        "selected_val_instances": [selected_instance_record(item) for item in plan.val_instances],
        "selected_test_instances": test.summary["selected_instances"],
    }
