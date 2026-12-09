"""Load a problem: its baseline model and its pool of instances."""

import json
from pathlib import Path

from .types import InstanceRecord, ProblemAssets
from .utils import resolve_path


def load_problem_assets(problem_dir: str, solver_name: str, instance_pool_path: str | None) -> ProblemAssets:
    """The baseline is `model.py`; the pool defaults to `cpmpy_instances_<solver>.json`."""
    problem_path = resolve_path(problem_dir)
    model_path = problem_path / "model.py"
    if instance_pool_path:
        pool_path = resolve_path(instance_pool_path)
    else:
        pool_path = problem_path / f"cpmpy_instances_{solver_name.lower().split(':', 1)[0]}.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing baseline model: {model_path}")
    if not pool_path.exists():
        raise FileNotFoundError(f"Missing instance file: {pool_path}. data/README.md explains how to build it.")
    return ProblemAssets(
        problem_dir=problem_path,
        baseline_model_path=model_path,
        baseline_model_code=model_path.read_text(encoding="utf-8"),
        instance_pool_path=pool_path,
    )


def load_instance_pool(path: Path) -> list[InstanceRecord]:
    """Read the instances the baseline solved, with their baseline runtimes."""
    records: list[InstanceRecord] = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        if row.get("baseline_solved") is False:
            continue
        instance_id = str(row.get("filename") or row.get("source_entry_name") or f"instance_{len(records)}")
        # build_model gets the instance data only, without the bookkeeping columns.
        payload = {
            key: value
            for key, value in row.items()
            if not key.startswith(("baseline_", "source_")) and key not in ("filename", "content_sha256")
        }
        records.append(
            InstanceRecord(
                instance_id=instance_id,
                source_entry_name=str(row.get("source_entry_name") or instance_id),
                baseline_time_s=float(row["baseline_time_s"]),
                payload=payload,
                raw_row=dict(row),
            )
        )
    return records
