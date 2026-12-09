"""Solution validity (Definition 1 of the paper).

The answer a candidate returns for an instance is added to the baseline model
as constraints. The answer is accepted when the constrained baseline is
satisfiable. This checks the returned answer only; it does not show that the
two models have the same solutions.
"""

import hashlib
import re
from pathlib import Path
from typing import Any

from .module_loader import load_module_from_path, unload_module
from .solvers import create_solver, solver_base_name
from .subprocess_runner import run_in_subprocess_with_timeout
from .utils import long_path


def verify_solution_with_baseline_code(
    baseline_code: str,
    instance: dict[str, Any],
    solution: dict[str, Any],
    solver_name: str,
    timeout_s: float,
    temp_dir: Path,
    tag: str,
) -> tuple[bool, str | None]:
    """Return (accepted, reason for rejection). `solution` maps baseline variable names to values."""
    return run_in_subprocess_with_timeout(
        entry_fn=_worker_verify_entry,
        entry_args=(baseline_code, instance, solution, solver_name, timeout_s, temp_dir, tag),
        worker_fn=_worker_verify,
        worker_args=(baseline_code, instance, solution, solver_name, timeout_s, temp_dir, tag),
        timeout_s=timeout_s,
        timeout_result=(False, "Baseline verification timed out."),
        crash_result=lambda exitcode: (
            False,
            f"Baseline verification subprocess exited unexpectedly with code {exitcode}",
        ),
    )


def _worker_verify_entry(queue, baseline_code, instance, solution, solver_name, timeout_s, temp_dir, tag) -> None:
    try:
        queue.put(_worker_verify(baseline_code, instance, solution, solver_name, timeout_s, temp_dir, tag))
    except Exception as exc:
        queue.put((False, f"Baseline verification crashed: {exc}"))


def _worker_verify(
    baseline_code: str,
    instance: dict[str, Any],
    solution: dict[str, Any],
    solver_name: str,
    timeout_s: float,
    temp_dir: Path,
    tag: str,
) -> tuple[bool, str | None]:
    if not isinstance(solution, dict):
        return False, f"Candidate solution must be a dict, got {type(solution).__name__}."
    injected = _inject_solution_constraints(baseline_code)
    if injected is None:
        return False, "Could not inject constraints into baseline build_model."

    long_path(temp_dir).mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"baseline_check_{_safe_tag(tag)}.py"
    long_path(temp_path).write_text(injected, encoding="utf-8")
    module_name = f"baseline_check_{_safe_tag(tag)}"
    module = None
    try:
        module = load_module_from_path(temp_path, module_name)
        if not module or not hasattr(module, "build_model"):
            return False, "Baseline module load failed after injection."
        setattr(module, "__solution__", solution)
        try:
            model, _extractor = module.build_model(instance)
        except Exception as exc:
            return False, f"Baseline build_model failed: {exc}"
        shape_error = _validate_solution_shape(_extractor, solution)
        if shape_error:
            return False, shape_error
        solver = create_solver(model, solver_name)
        if solver_base_name(solver_name) == "ortools" and hasattr(solver, "ort_solver"):
            is_sat = solver.solve(num_workers=1, time_limit=timeout_s)
        else:
            is_sat = solver.solve(time_limit=timeout_s)
        if not is_sat:
            return False, "Baseline UNSAT with candidate solution constraints."
        return True, None
    finally:
        unload_module(module_name)
        if module is not None:
            del module
        long_path(temp_path).unlink(missing_ok=True)


def _inject_solution_constraints(code: str) -> str | None:
    """Add `model += (<key> == <value>)` for every answer entry before `return model, extractor`."""
    lines = code.splitlines()
    pattern = re.compile(r"^\s*return\s+model\s*,\s*extractor\s*$")
    for idx, line in enumerate(lines):
        if pattern.match(line):
            indent = re.match(r"^(\s*)", line).group(1)
            injection = [
                f"{indent}# Injected constraints for semantic check",
                f"{indent}_solution = __solution__",
                f"{indent}for key, value in _solution.items():",
                f"{indent}    model += (eval(key, globals(), locals()) == value)",
            ]
            lines[idx:idx] = injection
            return "\n".join(lines) + "\n"
    return None


def _safe_tag(tag: str) -> str:
    digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()[:12]
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{tag}_{digest}")


def _validate_solution_shape(extractor, solution: dict[str, Any]) -> str | None:
    """Compare the keys and value types of the answer with those of the baseline extractor."""
    if extractor is None or not callable(extractor):
        return None
    try:
        expected = extractor()
    except Exception:
        return None
    if not isinstance(expected, dict):
        return None
    expected_keys = set(expected.keys())
    actual_keys = set(solution.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        bits = []
        if missing:
            bits.append(f"missing keys: {missing}")
        if extra:
            bits.append(f"extra keys: {extra}")
        return "Candidate solution shape mismatch with baseline extractor: " + ", ".join(bits)
    for key in sorted(expected_keys):
        expected_shape = _shape_signature(expected[key])
        actual_shape = _shape_signature(solution[key])
        if not _shape_compatible(expected_shape, actual_shape):
            return (
                "Candidate solution value type mismatch for key "
                f"{key!r}: expected {expected_shape}, got {actual_shape}"
            )
    return None


def _shape_signature(value: Any) -> Any:
    if isinstance(value, dict):
        return ("dict", {key: _shape_signature(val) for key, val in sorted(value.items())})
    if isinstance(value, list):
        inner = _shape_signature(value[0]) if value else "unknown"
        return ("list", inner)
    if isinstance(value, tuple):
        inner = _shape_signature(value[0]) if value else "unknown"
        return ("tuple", inner)
    if value is None:
        return "unknown"
    return type(value).__name__


def _shape_compatible(expected: Any, actual: Any) -> bool:
    if expected == "unknown":
        return True
    if isinstance(expected, tuple) and isinstance(actual, tuple):
        if expected[0] != actual[0]:
            return False
        if expected[0] in {"list", "tuple"}:
            return _shape_compatible(expected[1], actual[1])
        if expected[0] == "dict":
            expected_map = expected[1]
            actual_map = actual[1]
            if set(expected_map.keys()) != set(actual_map.keys()):
                return False
            return all(_shape_compatible(expected_map[key], actual_map[key]) for key in expected_map)
    return expected == actual
