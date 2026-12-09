"""Solve a streamlined model on a set of instances.

`Evaluator.evaluate` solves each instance once, in a child process, and checks
the answer against the baseline (see `reformulation.semantic_check`). Unlike
`reformulation.evaluation`, it has a time limit per instance and no cap on the
total time. It also goes on after a false UNSAT, an error or a wrong answer,
because StreamLLM keeps a streamliner that solves at least one instance.

`Evaluator.race` runs the streamliners of a portfolio and the baseline in
parallel on each instance, the way StreamLLM uses a portfolio.
"""

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from reformulation.config import ExperimentConfig
from reformulation.evaluation import _failed, _solve_candidate_once, _solve_worker
from reformulation.semantic_check import verify_solution_with_baseline_code
from reformulation.subprocess_runner import PROCESS_TIMEOUT_SLACK_S
from reformulation.types import InstanceRecord
from reformulation.utils import stable_hash, write_text

# A solver can report an answer slightly after its time limit. Such an answer counts as a timeout.
CAP_TOLERANCE_S = 1e-6


@dataclass(frozen=True)
class Outcome:
    """The result of one model on one instance."""

    instance_id: str
    status: str  # "solved", "timeout", "unsatisfiable", "error" or "invalid_witness" (a wrong answer)
    time_s: float  # the solve time of an answer returned in time, else the time limit
    cap_s: float  # the time limit
    witness_valid: bool | None  # whether the answer passed the baseline check; None without an answer
    error: str | None = None

    @property
    def correct(self) -> bool:
        return self.status == "solved" and bool(self.witness_valid)


@dataclass(frozen=True)
class Evaluator:
    """Solves models of one problem. The model files go to `run_dir`."""

    baseline_code: str
    solver_name: str
    seed: int
    timeout_s: float  # time limit per instance, unless `evaluate` gets other limits
    semantic_timeout_s: float  # time limit of the baseline check of one answer
    run_dir: Path

    @classmethod
    def from_config(cls, config: ExperimentConfig, baseline_code: str, run_dir: Path) -> "Evaluator":
        return cls(
            baseline_code=baseline_code,
            solver_name=config.problem.solver_name,
            seed=config.evaluation.seed,
            timeout_s=float(config.evaluation.per_instance_timeout_s),
            semantic_timeout_s=config.evaluation.semantic_check_timeout_s,
            run_dir=run_dir,
        )

    def evaluate(
        self, code: str, instances: Sequence[InstanceRecord], caps: Mapping[str, float] | None = None
    ) -> list[Outcome]:
        """Solve every instance once with the model `code`. `caps` maps an instance id to its time limit."""
        candidate_path = self.run_dir / "candidates" / f"{stable_hash(code)}.py"
        write_text(candidate_path, code)
        outcomes = []
        for instance in instances:
            cap = self.timeout_s if caps is None else float(caps[instance.instance_id])
            result = _solve_candidate_once(candidate_path, instance.payload, self.solver_name, cap, self.seed)
            outcomes.append(self._outcome(code, instance, result, cap))
        return outcomes

    def _outcome(self, code: str, instance: InstanceRecord, result: dict[str, Any], cap: float) -> Outcome:
        instance_id = instance.instance_id
        if not result.get("solved"):
            error = result.get("error")
            if error == "UNSATISFIABLE":
                status = "unsatisfiable"
            elif result.get("solver_status") == "TIMEOUT":
                status = "timeout"
            else:
                status = "error"
            return Outcome(instance_id, status, cap, cap, None, str(error) if error else None)
        elapsed = float(result.get("time_s") or 0.0)
        if elapsed > cap + CAP_TOLERANCE_S:
            return Outcome(instance_id, "timeout", cap, cap, None, "Solved after cap.")
        valid, reason = verify_solution_with_baseline_code(
            baseline_code=self.baseline_code,
            instance=instance.payload,
            solution=result.get("solution"),
            solver_name=self.solver_name,
            timeout_s=self.semantic_timeout_s,
            temp_dir=self.run_dir / "tmp",
            tag=f"streamllm_{stable_hash(code)}_{stable_hash(instance_id)}",
        )
        return Outcome(instance_id, "solved" if valid else "invalid_witness", elapsed, cap, valid, reason)

    def race(
        self, code_by_id: Mapping[str, str], portfolio: Sequence[str], instances: Sequence[InstanceRecord]
    ) -> list[dict[str, Any]]:
        """Race the portfolio and the baseline on every instance; one record per instance."""
        codes = {identifier: code_by_id[identifier] for identifier in portfolio}
        codes["baseline"] = self.baseline_code
        paths = {}
        for identifier, code in codes.items():
            paths[identifier] = self.run_dir / "portfolio_candidates" / f"{identifier}_{stable_hash(code)}.py"
            write_text(paths[identifier], code)
        return [self._race_on_instance(instance, paths) for instance in instances]

    def _race_on_instance(self, instance: InstanceRecord, paths: Mapping[str, Path]) -> dict[str, Any]:
        """Start one process per component and wait for the first answer that passes the baseline check.

        The race also ends when every component has returned or `timeout_s` has
        passed. The components that are still running are then terminated.
        """
        cap = self.timeout_s
        started = time.perf_counter()
        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue(maxsize=len(paths))
        processes = {}
        for identifier, path in paths.items():
            process = ctx.Process(
                target=_race_worker,
                args=(result_queue, identifier, str(path), instance.payload, self.solver_name, cap, self.seed),
            )
            process.start()
            processes[identifier] = process

        results: dict[str, dict[str, Any]] = {}
        winner = None
        winner_wall_time_s = None
        deadline = started + cap + PROCESS_TIMEOUT_SLACK_S
        try:
            while processes and winner is None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    identifier, result = result_queue.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    _record_crashed(processes, results)
                    continue
                processes.pop(identifier).join(timeout=0.1)
                results[identifier] = result
                if not result.get("solved"):
                    continue
                if float(result.get("time_s") or 0.0) > cap + CAP_TOLERANCE_S:
                    results[identifier] = {**result, **_failed("Solved after cap.", "TIMEOUT", cap)}
                    continue
                valid, reason = verify_solution_with_baseline_code(
                    self.baseline_code,
                    instance.payload,
                    result.get("solution"),
                    self.solver_name,
                    self.semantic_timeout_s,
                    self.run_dir / "tmp",
                    f"portfolio_{stable_hash(identifier + instance.instance_id)}",
                )
                if valid:
                    winner = identifier
                    winner_wall_time_s = time.perf_counter() - started
                else:
                    result["witness_error"] = reason
        finally:
            elapsed = max(0.0, time.perf_counter() - started)
            _record_queued(result_queue, processes, results, winner_found=bool(winner))
            _stop_running(processes, results, elapsed, winner_found=bool(winner))
        return {
            "instance_id": instance.instance_id,
            "winner": winner,
            "rescued_by_baseline": winner == "baseline",
            "first_valid_solution_wall_time_s": winner_wall_time_s,
            "completion_wall_time_s": time.perf_counter() - started,
            "worker_wall_seconds_until_stop": sum(float(value.get("time_s") or 0.0) for value in results.values()),
            "component_results": results,
        }


def feedback_category(outcomes: Sequence[Outcome]) -> str:
    """The result of a streamliner as the LLM reads it in the feedback message."""
    failures = [item for item in outcomes if item.status in ("error", "invalid_witness")]
    if failures:
        return f"error: {failures[0].error or failures[0].status}"
    if outcomes and all(item.status == "unsatisfiable" for item in outcomes):
        return "all instances are unsatisfiable"
    if any(item.status == "solved" for item in outcomes):
        return "improvement"
    return "worse than original encoding"


def retained_times(outcomes: Sequence[Outcome], baseline_times: Mapping[str, float]) -> dict[str, float] | None:
    """Time per instance of a streamliner that StreamLLM keeps, or None when it is dropped.

    A streamliner is kept when it solves at least one instance with a correct
    answer. The instances it fails on count with the baseline time.
    """
    if not any(item.correct for item in outcomes):
        return None
    return {
        item.instance_id: item.time_s if item.correct else baseline_times[item.instance_id] for item in outcomes
    }


def _race_worker(result_queue, identifier, candidate_path, instance, solver_name, cap, seed) -> None:
    """Entry point of the process of one component."""
    try:
        result = _solve_worker(candidate_path, instance, solver_name, cap, seed)
    except Exception as exc:
        result = _failed(str(exc), "ERROR")
    result_queue.put((identifier, result))


def _record_crashed(processes: dict, results: dict[str, dict[str, Any]]) -> None:
    """Take the components whose process died without a result out of the race."""
    for identifier, process in list(processes.items()):
        if not process.is_alive() and process.exitcode not in (0, None):
            error = f"Portfolio subprocess exited unexpectedly with code {process.exitcode}"
            results[identifier] = _failed(error, "CRASH")
            del processes[identifier]


def _record_queued(result_queue, processes: dict, results: dict[str, dict[str, Any]], winner_found: bool) -> None:
    """Record the results that arrived while the answer of another component was checked.

    They can no longer win the race. They are kept for the worker time.
    """
    while True:
        try:
            identifier, result = result_queue.get_nowait()
        except queue.Empty:
            return
        process = processes.pop(identifier, None)
        if process is not None:
            process.join(timeout=0.1)
        result["not_considered_after_winner"] = winner_found
        results[identifier] = result


def _stop_running(processes: dict, results: dict[str, dict[str, Any]], elapsed: float, winner_found: bool) -> None:
    """Terminate the components that have no result yet and record why."""
    for identifier, process in processes.items():
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
            if winner_found:
                results[identifier] = _failed("Cancelled after portfolio winner.", "CANCELLED", elapsed)
            else:
                results[identifier] = _failed("Portfolio deadline reached.", "TIMEOUT", elapsed)
        elif process.exitcode == 0 and winner_found:
            error = "Process exited normally after another portfolio component won; its queued result was not used."
            results[identifier] = _failed(error, "NOT_COLLECTED")
        else:
            error = f"Portfolio subprocess exited unexpectedly with code {process.exitcode}"
            results[identifier] = _failed(error, "CRASH")
