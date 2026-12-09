"""Evaluate a model on a set of instances: Eval(m; B, S) in Algorithm 1 of the paper.

Each instance is solved once, in a child process and on a single thread. The
returned solution is checked against the baseline (see `semantic_check`). The
evaluation stops at the first wrong answer, false UNSAT or error.

Timeouts are handled in two ways:

* Training evaluations of a candidate have a cap on the total time. Reaching
  the cap ends the evaluation with label "timeout_budget". A solve that reaches
  the per-instance timeout before the cap also ends it ("timeout_instance").
* Baseline, validation and test evaluations have no cap. An instance that
  reaches the per-instance timeout counts as `timeout_score_multiplier` times
  the timeout (2 gives the PAR2 score), and the evaluation continues.
"""

import time
from pathlib import Path
from typing import Any

from .config import EvaluationConfig
from .module_loader import load_module_from_path, unload_module
from .semantic_check import verify_solution_with_baseline_code
from .solvers import create_solver, solver_base_name
from .subprocess_runner import run_in_subprocess_with_timeout
from .types import EvaluationSummary, InstanceEvalResult, InstanceRecord
from .utils import stable_hash


class Evaluator:
    def __init__(self, baseline_code: str, solver_name: str, work_dir: Path, keep_tmp_candidate_modules: bool = True):
        self.baseline_code = baseline_code
        self.solver_name = solver_name
        self.tmp_dir = work_dir / "tmp"
        self.keep_tmp_candidate_modules = keep_tmp_candidate_modules

    def evaluate(
        self,
        candidate_code: str,
        instances: list[InstanceRecord],
        evaluation_cfg: EvaluationConfig,
        iteration_timeout_s: float | None,
        timeout_score_multiplier: float = 1.0,
    ) -> EvaluationSummary:
        """Solve the instances in order; `iteration_timeout_s` is the cap on the total time."""
        cap = None if iteration_timeout_s is None else float(iteration_timeout_s)
        penalty = max(1.0, float(timeout_score_multiplier))
        per_instance_timeout = float(evaluation_cfg.per_instance_timeout_s)
        candidate_path = self.tmp_dir / f"candidate_eval_{stable_hash(candidate_code)}.py"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_path.write_text(candidate_code, encoding="utf-8")

        results: dict[str, InstanceEvalResult] = {}
        elapsed = 0.0
        invalid_label: str | None = None
        invalid_reason: str | None = None
        capped = False

        def record(instance, label, time_s=None, error=None, solved=False, timeout=False) -> None:
            results[instance.instance_id] = InstanceEvalResult(
                instance_id=instance.instance_id,
                mean_time_s=time_s,
                std_time_s=0.0,
                repeat_times_s=[] if time_s is None else [time_s],
                solved_repeats=int(solved),
                timeout_repeats=int(timeout),
                validity_label=label,
                error_label=error or None,
            )

        def stop_at_cap(index: int, time_s: float, error: str) -> None:
            """Charge the rest of the cap to instance `index`; the later ones are not solved."""
            nonlocal capped, elapsed
            capped = True
            elapsed = cap
            record(instances[index], "timeout_budget", time_s, error, timeout=True)
            for skipped in instances[index + 1 :]:
                record(skipped, "timeout_budget", None, "Iteration budget exhausted before this instance.", timeout=True)

        for index, instance in enumerate(instances):
            remaining = float("inf") if cap is None else cap - elapsed
            if remaining <= 1e-9:
                stop_at_cap(index, 0.0, "Iteration budget exhausted before this instance.")
                break

            solve_timeout = min(per_instance_timeout, remaining)
            result = _solve_candidate_once(
                candidate_path=candidate_path,
                instance=instance.payload,
                solver_name=self.solver_name,
                timeout_s=solve_timeout,
                seed=evaluation_cfg.seed,
            )

            if result["solver_status"] == "TIMEOUT" or (not result.get("error") and not result.get("solved")):
                killed = result["solver_status"] == "TIMEOUT"  # the solver did not stop by itself
                if cap is not None and (solve_timeout >= remaining or not killed):
                    stop_at_cap(
                        index,
                        solve_timeout if killed else remaining,
                        "Timed out within the remaining iteration budget."
                        if killed
                        else "Solver did not finish within the remaining iteration budget.",
                    )
                    break
                scored = solve_timeout * penalty
                elapsed += scored
                record(
                    instance,
                    "timeout_instance",
                    scored,
                    "Per-instance timeout reached." if killed else "Solver did not finish within the per-instance timeout.",
                    timeout=True,
                )
                if cap is not None:
                    break
                continue

            if result.get("error"):
                invalid_label = "invalid_unsat" if str(result["error"]) == "UNSATISFIABLE" else "invalid_error"
                invalid_reason = result["error"]
                record(instance, invalid_label, error=invalid_reason)
                break

            accepted, reason = verify_solution_with_baseline_code(
                baseline_code=self.baseline_code,
                instance=instance.payload,
                solution=result.get("solution"),
                solver_name=self.solver_name,
                timeout_s=float(evaluation_cfg.semantic_check_timeout_s),
                temp_dir=self.tmp_dir,
                tag=f"{instance.instance_id}_single",
            )
            if not accepted:
                invalid_label, invalid_reason = "invalid_semantic", reason
                record(instance, invalid_label, error=reason)
                break

            run_time = float(result["time_s"])
            elapsed += run_time
            record(instance, "valid", run_time, solved=True)

        if not self.keep_tmp_candidate_modules:
            candidate_path.unlink(missing_ok=True)

        per_instance = [
            results.get(instance.instance_id)
            or InstanceEvalResult(instance.instance_id, None, 0.0, [], 0, 0, "not_evaluated")
            for instance in instances
        ]
        timeout_instances = sum(item.timeout_repeats > 0 for item in per_instance)
        total_time = elapsed if cap is None else min(elapsed, cap)
        summary = EvaluationSummary(
            valid=True,
            completed=False,
            capped_by_timeout=False,
            validity_label="valid",
            total_time_s=total_time,
            mean_instance_time_s=None,
            std_total_time_s=0.0,
            solved_instances=sum(item.solved_repeats > 0 for item in per_instance),
            total_instances=len(instances),
            timeout_instances=timeout_instances,
            unsat_instances=0,
            error_instances=0,
            semantic_invalid_instances=0,
            iteration_timeout_s=cap,
            per_instance=per_instance,
            timeout_score_multiplier=penalty,
        )
        if invalid_label is not None:
            summary.valid = False
            summary.validity_label = invalid_label
            summary.total_time_s = None
            summary.unsat_instances = int(invalid_label == "invalid_unsat")
            summary.error_instances = int(invalid_label == "invalid_error")
            summary.semantic_invalid_instances = int(invalid_label == "invalid_semantic")
            summary.stop_reason = invalid_reason
        elif capped:
            summary.capped_by_timeout = True
            summary.validity_label = "timeout_budget"
            summary.stop_reason = "Iteration budget reached."
        else:
            summary.mean_instance_time_s = total_time / len(instances) if instances else None
            if timeout_instances > 0:
                summary.validity_label = "timeout_instance"
                summary.stop_reason = "Per-instance timeout reached."
            else:
                summary.completed = True
        return summary


def _failed(error: str | None, status: str, time_s: float = 0.0) -> dict[str, Any]:
    return {"solved": False, "time_s": time_s, "error": error, "solver_status": status, "solution": None}


def _solve_candidate_once(
    candidate_path: Path,
    instance: dict[str, Any],
    solver_name: str,
    timeout_s: float,
    seed: int,
) -> dict[str, Any]:
    """Solve one instance in a child process.

    Returns a dict with keys solved, time_s, error, solver_status and solution.
    """
    args = (str(candidate_path), instance, solver_name, timeout_s, seed)
    return run_in_subprocess_with_timeout(
        entry_fn=_solve_worker_entry,
        entry_args=args,
        worker_fn=_solve_worker,
        worker_args=args,
        timeout_s=timeout_s,
        timeout_result=_failed(None, "TIMEOUT", float(timeout_s)),
        crash_result=lambda exitcode: _failed(
            f"Candidate evaluation subprocess exited unexpectedly with code {exitcode}", "CRASH"
        ),
    )


def _solve_worker_entry(queue, candidate_path_str, instance, solver_name, timeout_s, seed) -> None:
    try:
        queue.put(_solve_worker(candidate_path_str, instance, solver_name, timeout_s, seed))
    except Exception as exc:
        queue.put(_failed(str(exc), "ERROR"))


def _solve_worker(candidate_path_str: str, instance: dict[str, Any], solver_name: str, timeout_s: float, seed: int):
    """Build the model and solve it. The reported time is the time of the solve call."""
    candidate_path = Path(candidate_path_str)
    module_name = f"context_candidate_{stable_hash(candidate_path_str)}_{seed}"
    module = load_module_from_path(candidate_path, module_name)
    build_model = getattr(module, "build_model", None) if module else None
    if not build_model:
        return _failed(f"Could not load build_model from {candidate_path.name}", "LOAD_ERROR")
    try:
        model, extractor = build_model(instance)
        solver = create_solver(model, solver_name)
        start = time.perf_counter()
        if solver_base_name(solver_name) == "ortools" and hasattr(solver, "ort_solver"):
            solver.ort_solver.parameters.random_seed = int(seed)
            is_sat = solver.solve(num_workers=1, time_limit=timeout_s)
        else:
            is_sat = solver.solve(time_limit=timeout_s)
        elapsed = time.perf_counter() - start
        status = _solver_status_name(solver)
        if not is_sat:
            if status == "UNSATISFIABLE":
                return _failed("UNSATISFIABLE", status)
            return _failed(None, "TIMEOUT", float(timeout_s))
        return {
            "solved": True,
            "time_s": float(elapsed),
            "error": None,
            "solver_status": status,
            "solution": extractor() if callable(extractor) else None,
        }
    except MemoryError:
        return _failed("MemoryError", "OUT_OF_MEMORY")
    except Exception as exc:
        return _failed(str(exc), "ERROR")
    finally:
        unload_module(module_name)


def _solver_status_name(solver: Any) -> str:
    try:
        return solver.status().exitstatus.name
    except Exception:
        return "UNKNOWN"
