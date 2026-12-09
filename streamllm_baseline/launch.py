"""Launch the StreamLLM searches of a spec file.

    python -m streamllm_baseline.launch --spec streamllm_baseline/experiment_specs/<name>.json

A spec names a base configuration, the problems and the number of repetitions.
The launcher writes one configuration per problem and repetition to
`streamllm_baseline/matrix_configs/` and runs them in parallel, each with
`python -m streamllm_baseline.run`. The output of a run goes to
`streamllm_baseline/launcher_logs/`.

Launching a spec again skips the runs that completed. A run folder without a
complete summary is left as it is, and that run is not started again.
"""

import argparse
import copy
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from reformulation.utils import REPO_ROOT, resolve_path, write_json

DEFAULT_SPEC = REPO_ROOT / "streamllm_baseline" / "experiment_specs" / "deepseek_v4_flash.json"
DEFAULT_MAX_PARALLEL = 4


def generate_configs(spec_path: Path) -> list[Path]:
    """Write the configuration of every run of the spec, and a manifest that lists them."""
    spec = _load_json(spec_path)
    base = _load_json(resolve_path(spec["base_config_path"]))
    experiment_name = str(spec["experiment_name"])
    output_root = REPO_ROOT / "streamllm_baseline" / "matrix_configs" / _matrix_name(spec)
    paths: list[Path] = []
    for problem_dir in spec["problem_dirs"]:
        for run_index in range(1, int(spec["num_runs"]) + 1):
            config = copy.deepcopy(base)
            config["problem"]["problem_dir"] = str(problem_dir)
            config["problem"]["experiment_name"] = experiment_name
            config["problem"]["llm_run_index"] = run_index
            path = output_root / Path(problem_dir).name / f"run_{run_index:02d}.json"
            write_json(path, config)
            paths.append(path)
    write_json(
        output_root / "manifest.json",
        {
            "spec_path": str(spec_path),
            "experiment_name": experiment_name,
            "config_count": len(paths),
            "configs": [str(path.relative_to(REPO_ROOT)) for path in paths],
        },
    )
    return paths


def run_state(config_path: Path) -> str:
    """State of the run of a configuration: "complete", "incomplete_existing" or "not_started"."""
    config = _load_json(config_path)
    problem = config["problem"]
    run_name = f"{Path(problem['problem_dir']).name}_run_{int(problem['llm_run_index']):02d}"
    run_dir = REPO_ROOT / config["logging"]["root_dir"] / problem["experiment_name"] / run_name
    try:
        if _load_json(run_dir / "summary.json").get("status") == "complete":
            return "complete"
    except (OSError, ValueError):
        pass
    if run_dir.exists() and any(run_dir.iterdir()):
        return "incomplete_existing"
    return "not_started"


def status(config_paths: list[Path]) -> dict[str, int]:
    """Number of runs in each state."""
    counts = {"planned": len(config_paths), "complete": 0, "incomplete_existing": 0, "not_started": 0}
    for path in config_paths:
        counts[run_state(path)] += 1
    return counts


def run_one(config_path: Path, log_root: Path) -> tuple[Path, str, int]:
    """Run one configuration in a child process, unless its run folder already has content.

    Returns the configuration, what happened and the return code.
    """
    state = run_state(config_path)
    if state == "complete":
        return config_path, "skipped_complete", 0
    if state == "incomplete_existing":
        return config_path, "blocked_incomplete_existing", 2
    log_path = log_root / config_path.relative_to(config_path.parents[2]).with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _log(f"starting config={config_path.relative_to(REPO_ROOT)} stdout={log_path.relative_to(REPO_ROOT)}")
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            [sys.executable, "-u", "-m", "streamllm_baseline.run", "--config", str(config_path)],
            cwd=REPO_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    return config_path, "complete" if completed.returncode == 0 else "failed", completed.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--max-parallel", type=int, default=None, help="Runs at the same time. Default: the spec.")
    parser.add_argument("--generate-only", action="store_true", help="Write the configurations and stop.")
    parser.add_argument("--status-only", action="store_true", help="Same as --generate-only.")
    args = parser.parse_args()
    spec_path = resolve_path(args.spec)
    spec = _load_json(spec_path)
    config_paths = generate_configs(spec_path)
    counts = status(config_paths)
    _log(" ".join(f"{key}={value}" for key, value in counts.items()))
    if args.generate_only or args.status_only:
        return 0
    if counts["incomplete_existing"]:
        _log("incomplete run directories will be left untouched; remaining not-started configs will still launch")

    max_parallel = int(args.max_parallel or spec.get("max_parallel") or DEFAULT_MAX_PARALLEL)
    log_root = REPO_ROOT / "streamllm_baseline" / "launcher_logs" / _matrix_name(spec)
    failed = False
    with ThreadPoolExecutor(max_workers=max_parallel) as executor:
        futures = [executor.submit(run_one, path, log_root) for path in config_paths]
        for future in as_completed(futures):
            path, state, returncode = future.result()
            _log(f"{state} rc={returncode} config={path.relative_to(REPO_ROOT)}")
            failed = failed or returncode != 0
    _log("final " + " ".join(f"{key}={value}" for key, value in status(config_paths).items()))
    return 1 if failed else 0


def _matrix_name(spec: dict[str, Any]) -> str:
    """Folder name of the configurations. Specs that share an experiment name set `matrix_name`."""
    return str(spec.get("matrix_name") or spec["experiment_name"])


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _log(message: str) -> None:
    print(f"[streamllm.launch] {message}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
