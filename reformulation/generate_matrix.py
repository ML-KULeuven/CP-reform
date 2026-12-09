"""Expand an experiment spec into one configuration file per run.

A spec (see `experiment_specs/`) lists problems, strategies and the number of
repetitions. The configurations are written three times under the output folder:

    all/<problem>/                           every configuration
    split_XX_of_YY/<problem>/                the same, divided into batches that run in parallel
    by_run/run_NN/split_XX_of_YY/<problem>/  the batches of one repetition
"""

from pathlib import Path
from typing import Any

from .config import SelectionConfig
from .cost import pricing_for_model
from .problem import load_instance_pool, load_problem_assets
from .selection import InstanceSelector
from .utils import write_json

# The ten configurations of the paper. `retention_x` is the number of retained
# attempts (the population size for EoH); `retention_y` is the number of
# fastest attempts that Hybrid adds to the last `retention_x`.
STRATEGY_SPECS: dict[str, dict[str, Any]] = {
    "sampling": {"retention_strategy": "sampling", "retention_x": 0, "retention_y": 0},
    "walk": {"retention_strategy": "walk", "retention_x": 1, "retention_y": 0},  # Last-1
    "elitist": {"retention_strategy": "elitist", "retention_x": 1, "retention_y": 0},  # Top-1
    # Top-5: its runs go to the folder "elitist_x5", apart from those of Top-1.
    "top5": {"retention_strategy": "elitist", "retention_x": 5, "retention_y": 0, "run_group_label": "elitist_x5"},
    "pdr": {"retention_strategy": "pdr", "retention_x": 5, "retention_y": 0},
    "pdr_warmstart": {"retention_strategy": "pdr_warmstart", "retention_x": 5, "retention_y": 0},
    "walk+elitist": {"retention_strategy": "walk+elitist", "retention_x": 1, "retention_y": 1},  # Hybrid
    "full_history": {"retention_strategy": "full_history", "retention_x": 0, "retention_y": 0},
    "eoh": {"retention_strategy": "eoh", "retention_x": 5, "retention_y": 0},
    "eoh_feedback": {"retention_strategy": "eoh_feedback", "retention_x": 5, "retention_y": 0},
}


def resolve_strategies(entries: list[Any]) -> list[dict[str, Any]]:
    """Look up the strategies of a spec: names, or {"name", "retention_x", "retention_y"} to override the counts."""
    strategies = []
    for entry in entries:
        name = entry if isinstance(entry, str) else str(entry.get("name") or entry.get("retention_strategy"))
        if name not in STRATEGY_SPECS:
            raise ValueError(f"Unknown strategy {name!r}; expected one of {sorted(STRATEGY_SPECS)}")
        strategy = dict(STRATEGY_SPECS[name])
        if isinstance(entry, dict):
            strategy.update({key: int(entry[key]) for key in ("retention_x", "retention_y") if key in entry})
        strategies.append(strategy)
    return strategies


def generate_matrix_configs(spec: dict[str, Any], output_dir: Path, num_runs: int | None = None) -> dict[str, Any]:
    """Write the configurations of `spec` and a `manifest.json`; return the manifest."""
    strategies = resolve_strategies(spec["strategies"])
    num_runs = int(num_runs or spec["num_runs"])
    num_splits = int(spec.get("num_splits") or len(spec["problem_dirs"]) * len(strategies))
    solver_name = str(spec.get("solver_name", "ortools"))
    require_full_selection = bool(spec.get("require_full_selection", True))
    sections = _shared_sections(spec)

    problem_selection = [
        _check_selection(str(problem_dir), solver_name, sections["selection"]) for problem_dir in spec["problem_dirs"]
    ]
    problem_dirs = [
        item["problem_dir"] for item in problem_selection if item["supported"] or not require_full_selection
    ]
    if not problem_dirs:
        raise ValueError("No problem has enough selected instances for this spec.")

    all_dir = output_dir / "all"
    by_run_dir = output_dir / "by_run"
    split_dirs = [output_dir / f"split_{index + 1:02d}_of_{num_splits:02d}" for index in range(num_splits)]
    config_paths = []
    # All repetitions of a (problem, strategy) pair go to the same split, so two
    # parallel batches never allocate run folders in the same place.
    pairs = [(problem_dir, strategy) for problem_dir in problem_dirs for strategy in strategies]
    for pair_index, (problem_dir, strategy) in enumerate(pairs):
        split_dir = split_dirs[pair_index % num_splits]
        problem_name = Path(problem_dir).name
        label = str(strategy.get("run_group_label") or strategy["retention_strategy"])
        for run_index in range(1, num_runs + 1):
            config = {
                "problem": {
                    "problem_dir": problem_dir,
                    "solver_name": solver_name,
                    "experiment_name": str(spec["experiment_name"]),
                    "max_iterations": int(spec["max_iterations"]),
                    "llm_run_index": run_index,
                },
                **sections,
                "context": {
                    "retention_strategy": strategy["retention_strategy"],
                    "retention_x": strategy["retention_x"],
                    "retention_y": strategy["retention_y"],
                    "keep_invalid_history": True,
                },
                "logging": {
                    "root_dir": "reformulation/logs",
                    "save_prompt_messages": True,
                    "save_rendered_prompts": False,
                    "save_raw_payloads": False,
                    "embed_raw_payload_in_exchange": False,
                    "embed_prompt_messages_in_exchange": False,
                    "save_context_snapshots": False,
                    "save_full_selection_plan": False,
                    "keep_tmp_candidate_modules": False,
                    "run_group_label": label,
                },
            }
            filename = f"{problem_name}__{label}__run_{run_index:02d}.json"
            write_json(all_dir / problem_name / filename, config)
            write_json(split_dir / problem_name / filename, config)
            write_json(by_run_dir / f"run_{run_index:02d}" / split_dir.name / problem_name / filename, config)
            config_paths.append(str(all_dir / problem_name / filename))

    selection, evaluation, llm = sections["selection"], sections["evaluation"], sections["llm"]
    manifest = {
        "experiment_name": str(spec["experiment_name"]),
        "provider": llm["provider"],
        "model": llm["model"],
        "solver_name": solver_name,
        "num_runs": num_runs,
        "num_splits": num_splits,
        "split_manifest_path": selection["split_manifest_path"],
        "split_strategy": selection["split_strategy"],
        "min_baseline_time_s": selection["min_baseline_time_s"],
        "max_baseline_time_s": selection["max_baseline_time_s"],
        "bin_count": selection["bin_count"],
        "selection_seed": selection["seed"],
        "train_per_bin": selection["train_per_bin"],
        "val_per_bin": selection["val_per_bin"],
        "test_per_bin": selection["test_per_bin"],
        "context_window_tokens": llm.get("context_window_tokens"),
        "max_output_tokens": llm.get("max_output_tokens"),
        "output_token_safety_margin": llm["output_token_safety_margin"],
        "max_output_token_fraction": llm["max_output_token_fraction"],
        "request_timeout_s": llm["request_timeout_s"],
        "reasoning_effort": llm["reasoning_effort"],
        "iteration_timeout_multiplier": evaluation["iteration_timeout_multiplier"],
        "iteration_timeout_cap_s": evaluation["iteration_timeout_cap_s"],
        "per_instance_timeout_s": evaluation["per_instance_timeout_s"],
        "par_timeout_multiplier": evaluation["par_timeout_multiplier"],
        "semantic_check_timeout_s": evaluation["semantic_check_timeout_s"],
        "seed": evaluation["seed"],
        "adaptive_capping": evaluation["adaptive_capping"],
        "require_full_selection": require_full_selection,
        "problem_dirs": problem_dirs,
        "skipped_problem_dirs": [
            item["problem_dir"] for item in problem_selection if item["problem_dir"] not in problem_dirs
        ],
        "problem_selection": problem_selection,
        "strategies": strategies,
        "configs": config_paths,
        "config_count": len(config_paths),
        "all_dir": str(all_dir),
        "split_dirs": [str(path) for path in split_dirs],
        "by_run_dir": str(by_run_dir),
        "by_run_split_dirs": {
            f"run_{run_index:02d}": [str(by_run_dir / f"run_{run_index:02d}" / path.name) for path in split_dirs]
            for run_index in range(1, num_runs + 1)
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _shared_sections(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The llm, selection and evaluation sections, which every configuration of a spec shares."""
    llm_spec = spec.get("llm", {})
    selection_spec = spec["selection"]
    evaluation_spec = spec.get("evaluation", {})
    model = str(spec["model"])
    input_cost, cached_input_cost, output_cost = pricing_for_model(model)
    llm = {
        "provider": str(spec["provider"]),
        "model": model,
        "api_key_env": str(spec["api_key_env"]),
        "backup_api_key_envs": [str(name) for name in spec.get("backup_api_key_envs") or []] or None,
        "input_cost_per_million": input_cost,
        "cached_input_cost_per_million": cached_input_cost,
        "output_cost_per_million": output_cost,
        "context_window_tokens": llm_spec.get("context_window_tokens"),
        "max_output_tokens": llm_spec.get("max_output_tokens"),
        "output_token_safety_margin": int(llm_spec.get("output_token_safety_margin", 1024)),
        "max_output_token_fraction": float(llm_spec.get("max_output_token_fraction", 1.0)),
        "repair_truncated_missing_code": True,
        "reasoning_enabled": True,
        "reasoning_effort": str(llm_spec.get("reasoning_effort", "high")),
        "max_retries": 1,
        "request_timeout_s": llm_spec.get("request_timeout_s", 600.0),
    }
    return {
        # Unset options are left out, except the request timeout: null means no timeout.
        "llm": {key: value for key, value in llm.items() if value is not None or key == "request_timeout_s"},
        "selection": {
            "split_manifest_path": selection_spec.get("split_manifest_path"),
            "split_strategy": str(selection_spec.get("split_strategy", "stratified_runtime")),
            "min_baseline_time_s": float(selection_spec["min_baseline_time_s"]),
            "max_baseline_time_s": selection_spec.get("max_baseline_time_s"),
            "bin_count": int(selection_spec["bin_count"]),
            "seed": int(selection_spec.get("seed", 42)),
            "train_per_bin": int(selection_spec.get("train_per_bin", 1)),
            "val_per_bin": int(selection_spec.get("val_per_bin", 1)),
            "test_per_bin": int(selection_spec.get("test_per_bin", 2)),
        },
        "evaluation": {
            "iteration_timeout_multiplier": float(evaluation_spec.get("iteration_timeout_multiplier", 1.5)),
            "iteration_timeout_cap_s": evaluation_spec.get("iteration_timeout_cap_s", 900.0),
            "per_instance_timeout_s": float(evaluation_spec.get("per_instance_timeout_s", 300.0)),
            "par_timeout_multiplier": float(evaluation_spec.get("par_timeout_multiplier", 2.0)),
            "semantic_check_timeout_s": float(evaluation_spec.get("semantic_check_timeout_s", 60.0)),
            "seed": int(evaluation_spec.get("seed", 42)),
            "adaptive_capping": bool(evaluation_spec.get("adaptive_capping", True)),
        },
    }


def _check_selection(problem_dir: str, solver_name: str, selection: dict[str, Any]) -> dict[str, Any]:
    """Select the instances of a problem and report whether every split is complete."""
    cfg = SelectionConfig(**selection)
    report = {
        "problem_dir": problem_dir,
        "problem_name": Path(problem_dir).name,
        "raw_total_available_instances": 0,
        "filtered_available_instances": 0,
        "requested_train_count": cfg.bin_count * cfg.train_per_bin,
        "actual_train_count": 0,
        "actual_val_count": 0,
        "actual_test_count": 0,
        "supports_full_pairing": False,
        "supported": False,
    }
    try:
        assets = load_problem_assets(problem_dir, solver_name, None)
        plan = InstanceSelector().select_plan(load_instance_pool(assets.instance_pool_path), cfg)
    except Exception as exc:
        return {**report, "skip_reason": f"{type(exc).__name__}: {exc}"}
    supported = plan.supports_full_pairing and (
        plan.actual_train_count == cfg.bin_count * cfg.train_per_bin
        and plan.actual_val_count == cfg.bin_count * cfg.val_per_bin
        and plan.actual_test_count == cfg.bin_count * cfg.test_per_bin
    )
    return {
        **report,
        "raw_total_available_instances": plan.raw_total_available_instances,
        "filtered_available_instances": plan.total_available_instances,
        "requested_train_count": plan.requested_train_count,
        "actual_train_count": plan.actual_train_count,
        "actual_val_count": plan.actual_val_count,
        "actual_test_count": plan.actual_test_count,
        "id_region_count": plan.id_region_count,
        "supports_full_pairing": plan.supports_full_pairing,
        "supported": supported,
        "skip_reason": "" if supported else "insufficient selected train/test pairs after min_baseline_time_s cutoff",
    }
