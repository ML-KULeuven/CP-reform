"""Launch an experiment from a spec file.

    # short version of the spec first: few iterations, one problem, one repetition
    python -m reformulation.launch --spec reformulation/experiment_specs/<name>.json --smoke

    # the experiment: write the configurations, then run them in parallel
    python -m reformulation.launch --spec reformulation/experiment_specs/<name>.json

    # only one repetition of every (problem, strategy) pair
    python -m reformulation.launch --spec ... --run_index 3

Launching a spec again skips the runs that already completed.
"""

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from .generate_matrix import generate_matrix_configs, resolve_strategies
from .run import run_matrix_parallel
from .utils import REPO_ROOT, resolve_path

log = logging.getLogger(__name__)

DEFAULT_MAX_PARALLEL = 12
LOGS_ROOT = REPO_ROOT / "reformulation" / "logs"


def load_spec(path: Path) -> dict[str, Any]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if not spec["problem_dirs"]:
        raise ValueError("Spec problem_dirs must be non-empty")
    resolve_strategies(spec["strategies"])  # rejects unknown names before anything runs
    return spec


def matrix_dir_for_spec(spec: dict[str, Any]) -> Path:
    """Where the configurations go. Specs that share an experiment name set `matrix_name` to keep theirs apart."""
    return REPO_ROOT / "reformulation" / "matrix_configs" / str(spec.get("matrix_name") or spec["experiment_name"])


def derive_smoke_spec(spec: dict[str, Any], tag: str) -> dict[str, Any]:
    """A short variant of a spec, set by its `smoke` section."""
    smoke = spec.get("smoke") or {}
    derived = copy.deepcopy(spec)
    derived["experiment_name"] = f"{spec['experiment_name']}_smoke_{tag}"
    derived.pop("matrix_name", None)
    derived["problem_dirs"] = list(smoke.get("problem_dirs") or spec["problem_dirs"][:1])
    if smoke.get("strategies") not in (None, "all"):
        derived["strategies"] = list(smoke["strategies"])
    derived["max_iterations"] = int(smoke.get("max_iterations", 3))
    derived["num_runs"] = int(smoke.get("num_runs", 1))
    derived["num_splits"] = len(derived["problem_dirs"]) * len(derived["strategies"])
    return derived


def smoke_report(experiment_name: str, logs_root: Path = LOGS_ROOT) -> tuple[bool, list[str]]:
    """Check the runs of a smoke experiment: each completed all iterations and parsed a model."""
    experiment_dir = logs_root / experiment_name
    run_dirs = sorted(path.parent for path in experiment_dir.rglob("run_status.json"))
    lines = [f"smoke report for {experiment_name}: {len(run_dirs)} runs"]
    ok = bool(run_dirs)
    total_cost = 0.0
    for run_dir in run_dirs:
        label = run_dir.relative_to(experiment_dir).as_posix()
        try:
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
            summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            lines.append(f"FAIL {label}: the run did not finish")
            ok = False
            continue
        iterations = summary["iterations"]
        parsed = sum(1 for row in iterations if row["parse_status"] == "ok")
        cost = float(summary["iteration_aggregates"]["total_llm_cost_usd"])
        total_cost += cost
        problems = []
        if status["state"] != "completed" or status["stopped_early_reason"]:
            problems.append(f"state {status['state']}, stopped early: {status['stopped_early_reason']}")
        if len(iterations) != config["problem"]["max_iterations"]:
            problems.append(f"{len(iterations)}/{config['problem']['max_iterations']} iterations")
        if not parsed:
            problems.append("no answer contained a runnable model")
        if problems:
            ok = False
            lines.append(f"FAIL {label}: {'; '.join(problems)}")
        else:
            lines.append(f"ok   {label}: {parsed}/{len(iterations)} answers parsed, LLM cost ${cost:.3f}")
    lines.append(f"total LLM cost ${total_cost:.3f}")
    lines.append("READY to launch the experiment" if ok else "NOT READY: see the failures above")
    return ok, lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Write the configurations of an experiment spec and run them.")
    parser.add_argument("--spec", required=True, help="Path to the experiment spec JSON.")
    parser.add_argument("--max_parallel", type=int, default=None, help="Parallel batches (default: the spec's, or 12).")
    parser.add_argument("--run_index", type=int, default=None, help="Run only this repetition, for example 3.")
    parser.add_argument("--smoke", action="store_true", help="Run the short variant of the spec and report on it.")
    parser.add_argument("--generate_only", action="store_true", help="Write the configurations and exit.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout)

    spec = load_spec(resolve_path(args.spec))
    max_parallel = int(args.max_parallel or spec.get("max_parallel") or DEFAULT_MAX_PARALLEL)
    if args.smoke and args.run_index is not None:
        raise SystemExit("--smoke and --run_index cannot be combined.")

    if args.smoke:
        smoke_spec = derive_smoke_spec(spec, time.strftime("%Y%m%d_%H%M%S"))
        manifest = generate_matrix_configs(smoke_spec, matrix_dir_for_spec(smoke_spec))
        log.info("smoke experiment %s: %d configurations", smoke_spec["experiment_name"], manifest["config_count"])
        if args.generate_only:
            return 0
        run_matrix_parallel(
            matrix_dir_for_spec(smoke_spec), max_parallel=min(max_parallel, int(smoke_spec["num_splits"]))
        )
        ok, lines = smoke_report(smoke_spec["experiment_name"])
        for line in lines:
            log.info(line)
        return 0 if ok else 1

    num_runs = max(int(spec["num_runs"]), int(args.run_index or 0))
    manifest = generate_matrix_configs(spec, matrix_dir_for_spec(spec), num_runs=num_runs)
    log.info("wrote %d configurations to %s", manifest["config_count"], manifest["all_dir"])
    if manifest["skipped_problem_dirs"]:
        log.warning("skipped problems without a complete instance split: %s", manifest["skipped_problem_dirs"])
    if args.generate_only:
        return 0

    launch_dir = matrix_dir_for_spec(spec)
    if args.run_index is not None:
        launch_dir = launch_dir / "by_run" / f"run_{args.run_index:02d}"
    report = run_matrix_parallel(launch_dir, max_parallel=max_parallel)
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
