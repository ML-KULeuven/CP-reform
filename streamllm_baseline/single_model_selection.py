"""Return one streamlined model per StreamLLM search run ("StreamLLM-single" in the paper).

    python -m streamllm_baseline.single_model_selection --source-dir <search runs> --output-dir <new folder>

A StreamLLM search returns a portfolio of three streamliners. The search
strategies of the paper return one model, selected on the validation
instances. This script selects one model from a finished StreamLLM run in the
same way, without new LLM calls:

1. Read the training evaluations of the run and collect its incumbents: each
   streamliner that saved more training time than every streamliner before it.
2. Solve the baseline and the model of each incumbent on the validation
   instances. Among the models that solve every validation instance with a
   correct answer, select the one with the lowest total runtime.
3. Solve the baseline and the selected model on the test instances.

The speedup of a run is the test runtime of the baseline divided by that of
the selected model. It is 1 when the baseline is selected and 0.5 when the
selected model fails on a test instance (timeout, false UNSAT, error or wrong
answer).

The search runs are only read. The output folder must not exist. It gets a
folder per run with `validation/`, `selection.json`, `test/` and
`summary.json`, and the files `aggregate_run_metrics.csv` and
`aggregate_summary.json` over all runs.
"""

import argparse
import csv
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from reformulation.config import load_experiment_config
from reformulation.problem import load_instance_pool, load_problem_assets
from reformulation.selection import InstanceSelector
from reformulation.types import InstanceRecord
from reformulation.utils import relative_to_repo, resolve_path, write_json

from .evaluation import Evaluator
from .run import CANDIDATES_PER_CALL

DEFAULT_SOURCE_DIR = Path("reformulation/logs/dsv4flash_aaai27_streamllm_all8_3runs")
DEFAULT_OUTPUT_DIR = Path("reformulation/logs/dsv4flash_aaai27_streamllm_single_model_selection")
PROTOCOL = "independent_strict_singleton_incumbents_validation_selected"
FAILED_MODEL_SPEEDUP = 0.5
# A new incumbent must save this much more training time than the best streamliner before it.
MIN_UTILITY_GAIN_S = 1e-9
AGGREGATE_COLUMNS = [
    "problem",
    "run_label",
    "strict_singleton_incumbent_count",
    "validation_candidate_count_including_baseline",
    "selected_model_id",
    "selected_is_baseline",
    "baseline_test_total_time_s",
    "selected_test_total_time_s",
    "raw_test_speedup",
    "effective_test_speedup",
    "test_valid",
    "test_instance_count",
    "training_false_unsat_count",
    "validation_false_unsat_model_count",
    "test_false_unsat_count",
    "test_timeout_count",
    "test_error_count",
    "test_invalid_witness_count",
]
_CANDIDATE_RE = re.compile(r"call_(\d{3})_streamliner_(\d+)")
_RUN_RE = re.compile(r"(?P<problem>.+)_run_(?P<run>\d+)")


@dataclass
class SourceRun:
    """What the selection reads from a finished search run."""

    path: Path
    problem: str
    run_label: str  # "run_01"
    baseline_times: dict[str, dict[str, float]]  # split -> instance id -> baseline runtime in the search run
    incumbents: list[dict[str, Any]]
    best_utility_saved_s: float  # the most training time a single streamliner saved
    parse_status_counts: dict[str, int]  # over all proposed streamliners
    outcome_counts: dict[str, int]  # over all training solves

    def model_code(self, identifier: str) -> str:
        return (self.path / "candidates" / f"{identifier}.py").read_text(encoding="utf-8")


def read_source_run(path: Path) -> SourceRun:
    """Read a search run and reconstruct its incumbents.

    Raises ValueError when the run did not complete or has no incumbent.
    """
    summary = _read_json(path / "summary.json")
    if summary.get("status") != "complete":
        raise ValueError(f"Source StreamLLM run is incomplete: {path}")
    identifiers = [
        f"call_{call_index:03d}_streamliner_{position}"
        for call_index in range(1, summary["call_count"] + 1)
        for position in range(1, CANDIDATES_PER_CALL + 1)
    ]
    evaluations = [
        (identifier, _read_json(path / "evaluations" / f"{identifier}_train.json")) for identifier in identifiers
    ]
    baseline_times = summary["baseline_times_s"]
    incumbents, best_utility = reconstruct_singleton_incumbents(evaluations, baseline_times["train"])
    if not incumbents:
        raise ValueError(f"No singleton incumbent reconstructed for {path}")
    parse_statuses = Counter(evaluation["parse_status"] for _, evaluation in evaluations)
    outcome_statuses = Counter(
        outcome["status"] for _, evaluation in evaluations for outcome in evaluation["outcomes"]
    )
    name = _RUN_RE.fullmatch(path.name)
    return SourceRun(
        path=path,
        problem=name.group("problem"),
        run_label=f"run_{int(name.group('run')):02d}",
        baseline_times=baseline_times,
        incumbents=incumbents,
        best_utility_saved_s=best_utility,
        parse_status_counts=dict(sorted(parse_statuses.items())),
        outcome_counts=dict(sorted(outcome_statuses.items())),
    )


def singleton_utility(outcomes: Sequence[Mapping[str, Any]], baseline_times: Mapping[str, float]) -> float:
    """Training time one streamliner saves: the StreamLLM objective of a portfolio with one member."""
    saved = 0.0
    for outcome in outcomes:
        if outcome["status"] == "solved" and outcome["witness_valid"] is True:
            saved += max(0.0, float(baseline_times[outcome["instance_id"]]) - float(outcome["time_s"]))
    return saved


def reconstruct_singleton_incumbents(
    evaluations: Sequence[tuple[str, Mapping[str, Any]]],
    baseline_times: Mapping[str, float],
) -> tuple[list[dict[str, Any]], float]:
    """Return the incumbents of a search run and the most training time a streamliner saved.

    `evaluations` holds the id and the saved training evaluation of every
    streamliner. They are replayed in the order of the search. A retained
    streamliner becomes an incumbent when it saves more than every streamliner
    before it.

    A streamliner that was proposed again replaced its earlier evaluation in
    the search. If the earlier evaluation is an incumbent, that incumbent takes
    the new id and stays one model.
    """
    incumbents: list[dict[str, Any]] = []
    best_utility = 0.0
    for identifier, evaluation in sorted(evaluations, key=lambda item: _candidate_order(item[0])):
        if evaluation.get("retained") is not True:
            continue
        utility = singleton_utility(evaluation["outcomes"], baseline_times)
        replaced = evaluation.get("replaces_retained_candidate")
        renamed = next((item for item in incumbents if item["identifier"] == replaced), None) if replaced else None
        if renamed is not None:
            renamed["identifier"] = identifier
            renamed["replacement_history"].append(identifier)
            renamed["latest_observed_utility_saved_s"] = utility
            renamed["max_observed_utility_saved_s"] = max(renamed["max_observed_utility_saved_s"], utility)

        if utility <= best_utility + MIN_UTILITY_GAIN_S:
            continue
        best_utility = utility
        if renamed is not None:
            renamed["strict_threshold_updated_by_replacement"] = True
            continue
        call_index, position = _candidate_order(identifier)
        incumbents.append(
            {
                "identifier": identifier,
                "call_index": call_index,
                "streamliner_position": position,
                "utility_saved_s": utility,
                "latest_observed_utility_saved_s": utility,
                "max_observed_utility_saved_s": utility,
                "replacement_history": [],
            }
        )
    return incumbents, best_utility


def summarize_outcomes(outcomes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Total runtime and failure counts of one model on a set of instances.

    The model is eligible, and has a total runtime, when it solves every instance with a correct answer.
    """
    counts = Counter(outcome["status"] for outcome in outcomes)
    eligible = all(outcome["status"] == "solved" and outcome["witness_valid"] is True for outcome in outcomes)
    return {
        "eligible": eligible,
        "total_time_s": sum(float(outcome["time_s"]) for outcome in outcomes) if eligible else None,
        "outcome_counts": dict(sorted(counts.items())),
        "false_unsat_count": counts["unsatisfiable"],
        "timeout_count": counts["timeout"],
        "error_count": counts["error"],
        "invalid_witness_count": counts["invalid_witness"],
    }


def choose_validation_winner(entries: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The eligible model with the lowest total runtime. The baseline wins a tie, then the lowest id."""

    def rank(entry: Mapping[str, Any]) -> tuple[float, int, str]:
        return float(entry["total_time_s"]), 0 if entry["is_baseline"] else 1, str(entry["identifier"])

    return min((entry for entry in entries if entry["eligible"]), key=rank)


def build_test_metrics(
    selected_identifier: str,
    selected_is_baseline: bool,
    selected_outcomes: Sequence[Mapping[str, Any]],
    baseline_total_time_s: float,
) -> dict[str, Any]:
    """Test speedup and failure counts of the selected model."""
    summary = summarize_outcomes(selected_outcomes)
    if selected_is_baseline:
        raw_speedup = effective_speedup = 1.0
    elif summary["eligible"]:
        raw_speedup = effective_speedup = float(baseline_total_time_s) / float(summary["total_time_s"])
    else:
        raw_speedup, effective_speedup = None, FAILED_MODEL_SPEEDUP
    return {
        "selected_model_id": selected_identifier,
        "selected_is_baseline": selected_is_baseline,
        "baseline_test_total_time_s": float(baseline_total_time_s),
        "selected_test_total_time_s": summary["total_time_s"],
        "raw_test_speedup": raw_speedup,
        "effective_test_speedup": effective_speedup,
        "test_valid": summary["eligible"],
        "test_outcome_counts": summary["outcome_counts"],
        "test_false_unsat_count": summary["false_unsat_count"],
        "test_timeout_count": summary["timeout_count"],
        "test_error_count": summary["error_count"],
        "test_invalid_witness_count": summary["invalid_witness_count"],
    }


def evaluate_source_run(source: SourceRun, output_run: Path) -> dict[str, Any]:
    """Select one model of a search run on the validation instances and solve the test instances with it.

    Writes the folder `output_run` and returns the content of its `summary.json`.
    """
    config = load_experiment_config(source.path / "config.json")
    assets = load_problem_assets(
        config.problem.problem_dir, config.problem.solver_name, config.selection.instance_pool_path
    )
    plan = InstanceSelector().select_plan(load_instance_pool(assets.instance_pool_path), config.selection)
    train = _instances_of_search_run(plan.train_instances, source.baseline_times["train"], "train")
    validation = _instances_of_search_run(plan.val_instances, source.baseline_times["validation"], "validation")
    test = _instances_of_search_run(plan.test_instances, source.baseline_times["test"], "test")
    if not train or not validation or not test:
        raise ValueError(f"Empty reconstructed split in {source.path}")
    output_run.mkdir(parents=True, exist_ok=False)
    evaluator = Evaluator.from_config(config, assets.baseline_model_code, output_run)

    entries = solve_validation_instances(source, validation, evaluator)
    winner = choose_validation_winner(entries)
    write_json(
        output_run / "selection.json",
        {
            "protocol": PROTOCOL,
            "source_run": relative_to_repo(source.path),
            "singleton_incumbents": source.incumbents,
            "validation_candidate_count_including_baseline": len(entries),
            "validation_entries": entries,
            "selected_model_id": winner["identifier"],
            "selected_is_baseline": winner["is_baseline"],
            "selected_validation_total_time_s": winner["total_time_s"],
        },
    )
    test_metrics = solve_test_instances(source, winner, test, evaluator)

    streamliner_entries = entries[1:]
    validation_outcome_counts: Counter[str] = Counter()
    for entry in streamliner_entries:
        validation_outcome_counts.update(entry["outcome_counts"])
    summary = {
        "status": "complete",
        "protocol": PROTOCOL,
        "problem": source.problem,
        "run_label": source.run_label,
        "source_run": relative_to_repo(source.path),
        "strict_singleton_incumbent_count": len(source.incumbents),
        "strict_singleton_incumbents": source.incumbents,
        "best_training_utility_saved_s": source.best_utility_saved_s,
        "training_parse_status_counts": source.parse_status_counts,
        "training_outcome_counts": source.outcome_counts,
        "training_false_unsat_count": source.outcome_counts.get("unsatisfiable", 0),
        "validation_candidate_count_including_baseline": len(entries),
        "validation_streamliner_outcome_counts": dict(sorted(validation_outcome_counts.items())),
        "validation_false_unsat_model_count": sum(entry["false_unsat_count"] > 0 for entry in streamliner_entries),
        "selected_validation_total_time_s": winner["total_time_s"],
        "test_instance_count": len(test),
        **test_metrics,
    }
    write_json(output_run / "summary.json", summary)
    return summary


def solve_validation_instances(
    source: SourceRun, validation: Sequence[InstanceRecord], evaluator: Evaluator
) -> list[dict[str, Any]]:
    """Solve the baseline and the model of every incumbent on the validation instances.

    Writes a file per model to `validation/` and returns the entry of every model, the baseline first.
    """
    folder = evaluator.run_dir / "validation"
    outcomes = _solve(evaluator, evaluator.baseline_code, validation)
    summary = summarize_outcomes(outcomes)
    write_json(
        folder / "baseline.json", {**summary, "identifier": "baseline", "is_baseline": True, "outcomes": outcomes}
    )
    if not summary["eligible"]:
        raise ValueError(f"Fresh validation baseline is unusable in {source.path}")
    entries = [{"identifier": "baseline", "is_baseline": True, **summary}]
    for incumbent in source.incumbents:
        identifier = incumbent["identifier"]
        outcomes = _solve(evaluator, source.model_code(identifier), validation)
        entry = {"identifier": identifier, "is_baseline": False, **summarize_outcomes(outcomes)}
        entries.append(entry)
        write_json(folder / f"{identifier}.json", {**entry, "outcomes": outcomes})
    return entries


def solve_test_instances(
    source: SourceRun, winner: Mapping[str, Any], test: Sequence[InstanceRecord], evaluator: Evaluator
) -> dict[str, Any]:
    """Solve the baseline and the selected model on the test instances.

    Writes `test/baseline.json` and `test/selected.json` and returns the test metrics of the selected model.
    """
    folder = evaluator.run_dir / "test"
    baseline_outcomes = _solve(evaluator, evaluator.baseline_code, test)
    baseline = summarize_outcomes(baseline_outcomes)
    write_json(folder / "baseline.json", {**baseline, "outcomes": baseline_outcomes})
    if not baseline["eligible"]:
        raise ValueError(f"Fresh test baseline is unusable in {source.path}")
    if winner["is_baseline"]:
        outcomes = baseline_outcomes
    else:
        outcomes = _solve(evaluator, source.model_code(winner["identifier"]), test)
    metrics = build_test_metrics(winner["identifier"], winner["is_baseline"], outcomes, baseline["total_time_s"])
    write_json(folder / "selected.json", {**metrics, "outcomes": outcomes})
    return metrics


def write_aggregate(summaries: Sequence[Mapping[str, Any]], source_dir: Path, output_dir: Path) -> None:
    """Write `aggregate_run_metrics.csv`, with one row per run, and `aggregate_summary.json`."""
    ordered = sorted(summaries, key=lambda summary: (summary["problem"], summary["run_label"]))
    rows = [{column: summary[column] for column in AGGREGATE_COLUMNS} for summary in ordered]
    with (output_dir / "aggregate_run_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AGGREGATE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    incumbent_counts = [row["strict_singleton_incumbent_count"] for row in rows]
    false_unsat_runs = sum(row["test_false_unsat_count"] > 0 for row in rows)
    false_unsat_instances = sum(row["test_false_unsat_count"] for row in rows)
    test_evaluations = sum(row["test_instance_count"] for row in rows)
    log_speedups = [math.log(float(row["effective_test_speedup"])) for row in rows]
    write_json(
        output_dir / "aggregate_summary.json",
        {
            "status": "complete",
            "protocol": PROTOCOL,
            "source_dir": relative_to_repo(source_dir),
            "run_count": len(rows),
            "incumbent_count_min": min(incumbent_counts),
            "incumbent_count_max": max(incumbent_counts),
            "incumbent_count_mean": sum(incumbent_counts) / len(incumbent_counts),
            "baseline_selected_run_count": sum(bool(row["selected_is_baseline"]) for row in rows),
            "false_unsat_run_count": false_unsat_runs,
            "false_unsat_run_fraction": false_unsat_runs / len(rows),
            "false_unsat_instance_count": false_unsat_instances,
            "test_instance_evaluation_count": test_evaluations,
            "false_unsat_instance_fraction": false_unsat_instances / test_evaluations,
            "timeout_run_count": sum(row["test_timeout_count"] > 0 for row in rows),
            "invalid_witness_run_count": sum(row["test_invalid_witness_count"] > 0 for row in rows),
            "effective_test_speedup_geomean": math.exp(sum(log_speedups) / len(log_speedups)),
        },
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate_order(identifier: str) -> tuple[int, int]:
    """(LLM call, position in the answer) of a streamliner id."""
    call_index, position = _CANDIDATE_RE.fullmatch(identifier).groups()
    return int(call_index), int(position)


def _solve(evaluator: Evaluator, code: str, instances: Sequence[InstanceRecord]) -> list[dict[str, Any]]:
    return [asdict(outcome) for outcome in evaluator.evaluate(code, instances)]


def _instances_of_search_run(
    split: Sequence[InstanceRecord], search_run_times: Mapping[str, float], split_name: str
) -> list[InstanceRecord]:
    """The instances of a split that the baseline solved in the search run. The search used only those."""
    missing = set(search_run_times) - {instance.instance_id for instance in split}
    if missing:
        raise ValueError(f"Saved {split_name} IDs are absent from the current frozen split: {sorted(missing)}")
    return [instance for instance in split if instance.instance_id in search_run_times]


def _discover_runs(source_dir: Path, run_names: Sequence[str]) -> list[Path]:
    """The run folders (`<problem>_run_<NN>`) of `source_dir`, or only the named ones."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Missing StreamLLM source directory: {source_dir}")
    runs = sorted(path for path in source_dir.iterdir() if path.is_dir() and _RUN_RE.fullmatch(path.name))
    if run_names:
        missing = set(run_names) - {path.name for path in runs}
        if missing:
            raise ValueError(f"Requested source runs were not found: {sorted(missing)}")
        runs = [path for path in runs if path.name in run_names]
    if not runs:
        raise ValueError(f"No StreamLLM source runs found in {source_dir}")
    return runs


def _prepare_output_root(source_dir: Path, output_dir: Path) -> None:
    """Create the output folder. It must be new and outside the folder of the search runs."""
    source = source_dir.resolve()
    output = output_dir.resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("Derived output must not be inside the source experiment tree")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite pre-existing derived output root: {output}")
    output.mkdir(parents=True, exist_ok=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR, help="Folder with the search runs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="New folder for the results.")
    parser.add_argument("--run-name", action="append", default=[], help="Use only this run. Can be repeated.")
    parser.add_argument("--max-parallel", type=int, default=1, help="Runs evaluated at the same time.")
    args = parser.parse_args()
    source_dir = resolve_path(args.source_dir)
    output_dir = resolve_path(args.output_dir)
    # Every search run is read first, so a run that cannot be used stops the script before anything is solved.
    sources = [read_source_run(path) for path in _discover_runs(source_dir, args.run_name)]
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be at least 1")
    _prepare_output_root(source_dir, output_dir)

    summaries: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
        futures = {
            executor.submit(evaluate_source_run, source, output_dir / source.path.name): source.path.name
            for source in sources
        }
        for future in as_completed(futures):
            run_name = futures[future]
            try:
                summary = future.result()
            except Exception as exc:
                failures.append((run_name, str(exc)))
                print(f"[streamllm.single-model] ERROR {run_name}: {type(exc).__name__}: {exc}", flush=True)
                continue
            summaries.append(summary)
            print(
                f"[streamllm.single-model] complete {run_name}: "
                f"incumbents={summary['strict_singleton_incumbent_count']} "
                f"selected={summary['selected_model_id']} "
                f"effective={summary['effective_test_speedup']:.3f}x "
                f"false_unsat={summary['test_false_unsat_count']}",
                flush=True,
            )

    if failures:
        write_json(
            output_dir / "failed_runs.json",
            {
                "status": "incomplete",
                "completed_run_count": len(summaries),
                "failure_count": len(failures),
                "failures": [{"run_name": run_name, "error": error} for run_name, error in sorted(failures)],
            },
        )
        raise RuntimeError(f"{len(failures)} run(s) failed; diagnostics are in {output_dir / 'failed_runs.json'}")
    write_aggregate(summaries, source_dir, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
