"""Final model selection on the validation instances, and the test evaluation.

Lines 11 and 12 of Algorithm 1 in the paper: among the training incumbents
that are solution-valid on the validation instances, and the baseline, return
the model with the lowest total validation runtime. The returned model is then
solved on the test instances. On validation and test there is no cap on the
total time, and a timed-out instance counts as twice the time limit (PAR2).
"""

from typing import Any

from .artifacts import RunArtifacts
from .baseline import BaselineReference
from .config import ExperimentConfig
from .evaluation import Evaluator
from .types import EvaluationSummary, Incumbent


def select_on_validation(
    incumbents: list[Incumbent],
    val: BaselineReference,
    evaluator: Evaluator,
    config: ExperimentConfig,
    artifacts: RunArtifacts,
) -> tuple[dict[str, Any], Incumbent | None]:
    """Return the content of `val_summary.json` and the selected incumbent (None: the baseline).

    A model must solve every validation instance within the per-instance
    timeout to be solution-valid, so a model with a validation timeout is not
    selected.
    """
    baseline_total = val.summary["total_time_s"]
    entries = [
        {
            "label": "baseline",
            "iteration": None,
            "model_id": "baseline",
            "train_total_time_s": None,
            "val_total_time_s": baseline_total,
            "val_validity_label": val.summary["validity_label"],
            "val_evaluated": False,
            "is_baseline": True,
        }
    ]
    candidates: list[Incumbent | None] = [None]
    for incumbent in incumbents:
        evaluation = evaluator.evaluate(
            incumbent.code,
            val.instances,
            config.evaluation,
            iteration_timeout_s=None,
            timeout_score_multiplier=float(config.evaluation.par_timeout_multiplier),
        )
        paths = artifacts.save_evaluation(f"val_evaluations/{incumbent.card_id}", evaluation)
        entry = {
            "label": f"iter_{incumbent.iteration:03d}",
            "iteration": incumbent.iteration,
            "model_id": incumbent.model_id,
            "train_total_time_s": incumbent.train_total_time_s,
            "val_total_time_s": evaluation.total_time_s if evaluation.valid else None,
            "val_validity_label": evaluation.validity_label,
            "val_evaluated": True,
            "is_baseline": False,
            "evaluation_summary_path": paths["summary_path"],
            "evaluation_instances_path": paths["instances_path"],
        }
        if not evaluation.valid:
            entry["val_error_label"] = evaluation.stop_reason
        entries.append(entry)
        candidates.append(incumbent)

    eligible = [
        index
        for index, entry in enumerate(entries)
        if entry["val_total_time_s"] is not None and entry["val_validity_label"] == "valid"
    ]
    best = min(
        eligible,
        key=lambda index: (
            float(entries[index]["val_total_time_s"]),
            entries[index]["iteration"] or -1,
            entries[index]["model_id"],
        ),
    )
    selected = entries[best]
    summary = {
        "skipped": False,
        "candidate_selection": "strict_train_incumbents",
        "train_incumbent_count": len(incumbents),
        "train_incumbent_iterations": [incumbent.iteration for incumbent in incumbents],
        "val_invalid_count": sum(1 for entry in entries if "val_error_label" in entry),
        "baseline_val_total_time_s": baseline_total,
        "val_entries": entries,
        "val_selected_iteration": selected["iteration"],
        "val_selected_model_id": selected["model_id"],
        "val_selected_total_time_s": selected["val_total_time_s"],
        "val_selected_label": selected["label"],
        "val_selected_is_baseline": selected["is_baseline"],
    }
    return summary, candidates[best]


def evaluate_on_test(
    selected: Incumbent | None,
    incumbents: list[Incumbent],
    test: BaselineReference,
    evaluator: Evaluator,
    config: ExperimentConfig,
    artifacts: RunArtifacts,
) -> dict[str, Any]:
    """Solve the selected model on the test instances; return the content of `test_summary.json`.

    The last training incumbent is also solved when validation selected another
    model. It is the model a run without validation would return, and the
    paper reports it for comparison. It never replaces the selected model.
    """
    par_multiplier = float(config.evaluation.par_timeout_multiplier)

    def solve(model: Incumbent) -> tuple[EvaluationSummary, dict[str, str]]:
        evaluation = evaluator.evaluate(
            model.code,
            test.instances,
            config.evaluation,
            iteration_timeout_s=None,
            timeout_score_multiplier=par_multiplier,
        )
        return evaluation, artifacts.save_evaluation(f"test_evaluations/{model.card_id}", evaluation)

    train_best = incumbents[-1] if incumbents else None
    coincided = train_best is selected
    # The test result of the selected model, if it has a test runtime.
    scored = {"iteration": None, "model_id": None, "total_time_s": None}

    if selected is None:
        selected_entry = {
            "iteration": None,
            "model_id": "baseline",
            "train_card_id": "baseline",
            "parse_status": "ok",
            "validity_label": "valid",
            "completed": True,
            "capped_by_timeout": False,
            "total_time_s": None,
            "mean_instance_time_s": None,
            "std_total_time_s": 0.0,
            "solved_instances": 0,
            "timeout_instances": 0,
            "error_label": None,
            "evaluation_summary_path": "",
            "evaluation_instances_path": "",
            "test_evaluated": False,
            "selected_by_val": True,
            "selected_by_train": coincided,
            "is_baseline_selection": True,
            "skip_reason": "baseline_selected_by_validation",
        }
    else:
        evaluation, paths = solve(selected)
        has_runtime = (
            evaluation.valid
            and evaluation.total_time_s is not None
            and evaluation.validity_label in ("valid", "timeout_instance")
        )
        if has_runtime:
            scored = {
                "iteration": selected.iteration,
                "model_id": selected.model_id,
                "total_time_s": float(evaluation.total_time_s),
            }
        selected_entry = _test_entry(selected, evaluation, paths, by_val=True, by_train=coincided)
    entries = [selected_entry]

    train_best_entry = None
    if train_best is not None and not coincided:
        evaluation, paths = solve(train_best)
        train_best_entry = _test_entry(train_best, evaluation, paths, by_val=False, by_train=True)
        entries.append(train_best_entry)

    for entry in entries:
        entry["train_selected_test_iteration"] = scored["iteration"]
        entry["train_selected_test_model_id"] = scored["model_id"]
        entry["train_selected_test_total_time_s"] = scored["total_time_s"]

    baseline = test.summary
    return {
        "provider": str(config.llm.provider),
        "model": config.llm.model,
        "solver_name": config.problem.solver_name,
        "skipped": False,
        "selection_mode": "validation",
        "baseline_test_summary": {
            "validity_label": baseline["validity_label"],
            "completed": baseline["completed"],
            "capped_by_timeout": baseline["capped_by_timeout"],
            "total_time_s": baseline["total_time_s"],
            "mean_instance_time_s": baseline["mean_instance_time_s"],
            "std_total_time_s": baseline["std_total_time_s"],
            "solved_instances": baseline["solved_instances"],
            "timeout_instances": baseline["timeout_instances"],
            "evaluation_summary_path": baseline["summary_path"],
            "evaluation_instances_path": baseline["instances_path"],
            "timeout_score_multiplier": baseline["timeout_score_multiplier"],
        },
        "test_phase_baseline": baseline,
        "candidate_iteration_timeout_s": None,
        "per_instance_timeout_s": float(config.evaluation.per_instance_timeout_s),
        "par_timeout_multiplier": par_multiplier,
        "iterations": entries,
        "evaluated_test_candidate_count": sum(1 for entry in entries if entry["test_evaluated"]),
        "best_valid_iteration": scored["iteration"],
        "best_valid_total_time_s": selected_entry["total_time_s"] if scored["iteration"] is not None else None,
        "selection_coincided": coincided,
        "train_best_iteration": train_best.iteration if train_best else None,
        "train_best_model_id": train_best.model_id if train_best else None,
        "train_best_test_evaluated": train_best_entry is not None,
        "train_best_test_total_time_s": train_best_entry["total_time_s"] if train_best_entry else None,
        "train_best_test_validity_label": train_best_entry["validity_label"] if train_best_entry else None,
        "train_selected_test_iteration": scored["iteration"],
        "train_selected_test_model_id": scored["model_id"],
        "train_selected_test_total_time_s": scored["total_time_s"],
    }


def _test_entry(
    model: Incumbent, evaluation: EvaluationSummary, paths: dict[str, str], *, by_val: bool, by_train: bool
) -> dict[str, Any]:
    return {
        "iteration": model.iteration,
        "model_id": model.model_id,
        "train_card_id": model.card_id,
        "parse_status": "ok",
        "validity_label": evaluation.validity_label,
        "completed": evaluation.completed,
        "capped_by_timeout": evaluation.capped_by_timeout,
        "total_time_s": evaluation.total_time_s,
        "mean_instance_time_s": evaluation.mean_instance_time_s,
        "std_total_time_s": evaluation.std_total_time_s,
        "solved_instances": evaluation.solved_instances,
        "timeout_instances": evaluation.timeout_instances,
        "error_label": evaluation.stop_reason,
        "evaluation_summary_path": paths["summary_path"],
        "evaluation_instances_path": paths["instances_path"],
        "test_evaluated": True,
        "selected_by_val": by_val,
        "selected_by_train": by_train,
        "is_baseline_selection": False,
        "skip_reason": None,
    }
