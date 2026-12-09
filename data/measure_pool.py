"""Time the baseline model on the instances of a pool.

Usage: python data/measure_pool.py PROBLEM PARAM_DIR [--workers N]

PROBLEM is a folder of data/. PARAM_DIR holds the Essence .param files of that
problem, for example EssenceCatalog/problems/csplib-prob008-VesselLoading/params.

The instances are solved in file-name order with OR-Tools CP-SAT, one solver
thread, seed 42 and a time limit of 300 s. Every instance the baseline solves
is written with its solve time to data/PROBLEM/cpmpy_instances_ortools.json.
The script stops after 1000 solved instances or after 24 hours.
"""
import argparse
import importlib.util
import json
import multiprocessing
import time
from pathlib import Path

import cpmpy as cp

from prepare_instances import DATA, load_parser

TIME_LIMIT_S = 300.0
SEED = 42
MAX_INSTANCES = 1000
MAX_HOURS = 24.0


def load_build_model(problem):
    spec = importlib.util.spec_from_file_location(f"baseline_{problem}", DATA / problem / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_model


def solve(task):
    """Parse one .param file and solve it with the baseline. Returns (row, solved)."""
    problem, path = task
    instance = load_parser(problem)(path.read_text(encoding="utf-8"))
    model, _ = load_build_model(problem)(instance)
    solver = cp.SolverLookup.get("ortools", model)
    solver.ort_solver.parameters.random_seed = SEED
    start = time.perf_counter()
    solved = solver.solve(num_workers=1, time_limit=TIME_LIMIT_S)
    elapsed = time.perf_counter() - start
    row = instance | {
        "filename": path.name,
        "source_entry_name": path.name,
        "baseline_solved": True,
        "baseline_time_s": elapsed,
    }
    return row, bool(solved)


def main():
    parser = argparse.ArgumentParser(description="Time the baseline model on the instances of a pool.")
    parser.add_argument("problem", help="Folder of data/, for example csplib-prob008-vessel-loading.")
    parser.add_argument("param_dir", type=Path, help="Folder with the .param files of the problem.")
    parser.add_argument("--workers", type=int, default=4, help="Instances solved at the same time.")
    args = parser.parse_args()

    tasks = [(args.problem, path) for path in sorted(args.param_dir.glob("*.param"))]
    deadline = time.perf_counter() + MAX_HOURS * 3600
    rows = []
    # A fresh process per instance, so that memory of one solve does not affect the next.
    with multiprocessing.Pool(args.workers, maxtasksperchild=1) as pool:
        for done, (row, solved) in enumerate(pool.imap(solve, tasks), start=1):
            if solved:
                rows.append(row)
            if done % 25 == 0:
                print(f"{done}/{len(tasks)} instances, {len(rows)} solved", flush=True)
            if len(rows) >= MAX_INSTANCES or time.perf_counter() > deadline:
                break
    target = DATA / args.problem / "cpmpy_instances_ortools.json"
    target.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} solved instances to {target}")


if __name__ == "__main__":
    main()
