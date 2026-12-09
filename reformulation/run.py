"""Command line: run one configuration, a folder of configurations, or a matrix.

    python -m reformulation.run --config <config.json>
    python -m reformulation.run --config_dir <folder>      # one after the other
    python -m reformulation.run --matrix_dir <folder>      # its split_XX_of_YY folders in parallel

`reformulation.launch` writes the configurations of an experiment and calls
the matrix mode. Rerunning a folder skips the runs that already completed.
"""

import argparse
import json
import logging
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .artifacts import run_group_dir
from .config import ExperimentConfig, load_experiment_config
from .search import run_search
from .utils import REPO_ROOT, resolve_path, write_json

log = logging.getLogger(__name__)

POLL_INTERVAL_S = 10.0


def find_done_run_dir(config: ExperimentConfig) -> Path | None:
    """The folder of a completed run of this configuration and repeat, if there is one.

    A run that stopped because the LLM could not be reached does not count.
    """
    repeat = int(config.problem.llm_run_index or 1)
    for run_dir in sorted(run_group_dir(config).glob("run_*")):
        try:
            status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
            saved_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        completed = (
            status.get("state") == "completed"
            and status.get("stopped_early_reason") != "consecutive_llm_call_errors"
        )
        if completed and int(saved_config["problem"].get("llm_run_index") or 1) == repeat:
            return run_dir
    return None


def run_batch(config_dir: Path) -> dict[str, Any]:
    """Run the configurations under `config_dir` in sequence; write `batch_report.json`.

    The batch stops when a run could not reach the LLM (for example an empty
    account). The remaining configurations are listed as aborted.
    """
    config_paths = sorted(
        path for path in config_dir.rglob("*.json") if path.name not in ("batch_report.json", "manifest.json")
    )
    report: dict[str, Any] = {
        "config_dir": str(config_dir),
        "total_configs": len(config_paths),
        "completed": [],
        "skipped": [],
        "failed": [],
        "stopped_early": [],
        "aborted": [],
        "current_config": None,
    }
    report_path = config_dir / "batch_report.json"
    for index, config_path in enumerate(config_paths, start=1):
        report["current_config"] = str(config_path)
        write_json(report_path, report)
        log.info("config %d/%d: %s", index, len(config_paths), config_path.name)
        try:
            config = load_experiment_config(config_path)
            done_run_dir = find_done_run_dir(config)
            if done_run_dir is not None:
                log.info("already completed in %s", done_run_dir)
                report["skipped"].append({"config_path": str(config_path), "existing_run_dir": str(done_run_dir)})
                continue
            summary = run_search(config)
            record = {
                "config_path": str(config_path),
                "problem_name": summary["problem_name"],
                "retention_strategy": summary["retention_strategy"],
                "retention_x": summary["retention_x"],
                "run_dir": summary["run_dir"],
            }
            if summary["stopped_early_reason"] == "consecutive_llm_call_errors":
                record["stopped_early_reason"] = "consecutive_llm_call_errors"
                report["stopped_early"].append(record)
                report["aborted"] = [str(path) for path in config_paths[index:]]
                log.error("the LLM could not be reached; %d configurations not attempted", len(report["aborted"]))
                break
            report["completed"].append(record)
        except Exception as exc:
            log.error("failed: %s: %s", type(exc).__name__, exc)
            report["failed"].append(
                {
                    "config_path": str(config_path),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
    report["current_config"] = None
    write_json(report_path, report)
    log.info(
        "batch finished: %d completed, %d skipped, %d failed, %d stopped early, %d aborted",
        *(len(report[key]) for key in ("completed", "skipped", "failed", "stopped_early", "aborted")),
    )
    return report


def run_matrix_parallel(matrix_dir: Path, *, max_parallel: int = 4) -> dict[str, Any]:
    """Run each `split_XX_of_YY` folder of `matrix_dir` as a batch in its own process.

    At most `max_parallel` batches run at a time. Their output goes to
    `batch_stdout.log` and `batch_stderr.log` in the split folder, and
    `parallel_batch_report.json` records which splits are pending, running, completed or failed.
    """
    split_dirs = sorted(
        path for path in matrix_dir.iterdir() if path.is_dir() and path.name.startswith("split_") and "_of_" in path.name
    )
    if not split_dirs:
        raise ValueError(f"No split_XX_of_YY folders in {matrix_dir}")
    if max_parallel < 1:
        raise ValueError("max_parallel must be >= 1")

    pending = list(split_dirs)
    running: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    started = time.monotonic()

    def write_report() -> None:
        write_json(
            matrix_dir / "parallel_batch_report.json",
            {
                "matrix_dir": str(matrix_dir),
                "max_parallel": max_parallel,
                "total_splits": len(split_dirs),
                "pending": [str(path) for path in pending],
                "running": [{"config_dir": str(job["config_dir"]), "pid": job["process"].pid} for job in running],
                "completed": completed,
                "failed": failed,
            },
        )

    log.info("running %d splits of %s, %d at a time", len(split_dirs), matrix_dir, max_parallel)
    while pending or running:
        while pending and len(running) < max_parallel:
            config_dir = pending.pop(0)
            stdout = (config_dir / "batch_stdout.log").open("w", encoding="utf-8")
            stderr = (config_dir / "batch_stderr.log").open("w", encoding="utf-8")
            process = subprocess.Popen(
                [sys.executable, "-m", "reformulation.run", "--config_dir", str(config_dir)],
                cwd=REPO_ROOT,
                stdout=stdout,
                stderr=stderr,
            )
            running.append(
                {"config_dir": config_dir, "process": process, "files": (stdout, stderr), "started": time.monotonic()}
            )
        write_report()

        for job in list(running):
            returncode = job["process"].poll()
            if returncode is None:
                continue
            running.remove(job)
            for handle in job["files"]:
                handle.close()
            config_dir = job["config_dir"]
            record = {
                "config_dir": str(config_dir),
                "returncode": returncode,
                "elapsed_s": time.monotonic() - job["started"],
                "stdout_log": str(config_dir / "batch_stdout.log"),
                "stderr_log": str(config_dir / "batch_stderr.log"),
                "batch_report": str(config_dir / "batch_report.json"),
            }
            (completed if returncode == 0 else failed).append(record)
            log.info("%s finished with return code %d", config_dir.name, returncode)
        if pending or running:
            time.sleep(POLL_INTERVAL_S)

    write_report()
    return {
        "matrix_dir": str(matrix_dir),
        "completed": completed,
        "failed": failed,
        "elapsed_s": time.monotonic() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="One configuration file.")
    mode.add_argument("--config_dir", help="Folder of configuration files, run in sequence.")
    mode.add_argument("--matrix_dir", help="Folder with split_XX_of_YY subfolders, run in parallel.")
    parser.add_argument("--max_parallel", type=int, default=4, help="Parallel splits, for --matrix_dir.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout)
    load_dotenv(REPO_ROOT / ".env")

    if args.matrix_dir:
        report = run_matrix_parallel(resolve_path(args.matrix_dir), max_parallel=args.max_parallel)
        return 1 if report["failed"] else 0
    if args.config_dir:
        # Exit code 2 tells the caller that the batch stopped because the LLM could not be reached.
        return 2 if run_batch(resolve_path(args.config_dir))["stopped_early"] else 0
    run_search(load_experiment_config(resolve_path(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
