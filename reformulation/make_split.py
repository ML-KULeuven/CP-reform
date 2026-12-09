"""Draw the train, validation and test instances of every problem and save them as a split file.

    python -m reformulation.make_split OUTPUT.json

Reads the measured pool of each problem (`data/<problem>/cpmpy_instances_ortools.json`,
written by `data/measure_pool.py`) and applies the selection of the paper: the
instances with a baseline runtime between 1 and 300 s are sorted by runtime and
cut into 8 bins of equal size, and 1 training, 1 validation and 2 test
instances are sampled from every bin. A spec uses the split through its
`selection.split_manifest_path` setting.
"""

import hashlib
import json
import sys
from pathlib import Path

from .config import SelectionConfig
from .problem import load_instance_pool, load_problem_assets
from .selection import InstanceSelector
from .utils import write_json

PROBLEMS = [
    "data/csplib-prob001-car-sequencing",
    "data/csplib-prob008-vessel-loading",
    "data/csplib-prob010-social-golfers",
    "data/csplib-prob028-balanced-incomplete-block-design",
    "data/csplib-prob030-balanced-academic-curriculum-problem",
    "data/csplib-prob036-fixed-length-error-correction-codes",
    "data/csplib-prob045-covering-array",
    "data/csplib-prob115-tail-assignment",
]
SELECTION = SelectionConfig(
    split_strategy="stratified_runtime",
    min_baseline_time_s=1.0,
    max_baseline_time_s=300.0,
    bin_count=8,
    seed=42,
    train_per_bin=1,
    val_per_bin=1,
    test_per_bin=2,
)


def make_split(problem_dirs: list[str], cfg: SelectionConfig = SELECTION) -> dict:
    """The split of every problem, in the format `selection.InstanceSelector` reads."""
    problems = {}
    for problem_dir in problem_dirs:
        assets = load_problem_assets(problem_dir, "ortools", None)
        plan = InstanceSelector().select_plan(load_instance_pool(assets.instance_pool_path), cfg)
        splits = {"train": plan.train_instances, "validation": plan.val_instances, "test": plan.test_instances}
        problems[assets.problem_dir.name] = {
            "raw_pool_count": plan.raw_total_available_instances,
            "eligible_pool_count": plan.total_available_instances,
            "splits": {
                name: [
                    {
                        "split": name,
                        "instance_id": record.instance_id,
                        "source_entry_name": record.source_entry_name,
                        "filename": record.raw_row.get("filename"),
                        "baseline_time_s": record.baseline_time_s,
                        "selection_bin_index": record.selection_bin_index,
                    }
                    for record in records
                ]
                for name, records in splits.items()
            },
            # False when a bin has too few instances for a complete split.
            "audit": {"passed": plan.supports_full_pairing},
        }
    manifest = {
        "selection": {
            "split_strategy": cfg.split_strategy,
            "min_baseline_time_s": cfg.min_baseline_time_s,
            "max_baseline_time_s": cfg.max_baseline_time_s,
            "bucket_count": cfg.bin_count,
            "train_per_bucket": cfg.train_per_bin,
            "validation_per_bucket": cfg.val_per_bin,
            "test_per_bucket": cfg.test_per_bin,
            "seed": cfg.seed,
        },
        "problems": problems,
    }
    # The loader checks this hash, so a split file cannot be edited by hand unnoticed.
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    manifest["content_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    split = make_split(PROBLEMS)
    write_json(Path(sys.argv[1]), split)
    for name, problem in split["problems"].items():
        counts = {key: len(items) for key, items in problem["splits"].items()}
        print(f"{name}: {counts} from {problem['eligible_pool_count']} eligible instances")
