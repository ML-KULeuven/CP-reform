"""Write a small split manifest for a test."""

import hashlib
import json
from pathlib import Path


def write_split_manifest(
    path: Path,
    *,
    train: list[tuple],
    validation: list[tuple],
    test: list[tuple],
    seed: int = 42,
    problem_name: str = "demo_problem",
) -> Path:
    """Each entry is (source_entry_name, baseline_time_s) or (source_entry_name, baseline_time_s, bin index)."""

    def items(entries: list[tuple]) -> list[dict]:
        return [
            {
                "source_entry_name": str(entry[0]),
                "baseline_time_s": float(entry[1]),
                "selection_bin_index": int(entry[2]) if len(entry) > 2 else index,
            }
            for index, entry in enumerate(entries, start=1)
        ]

    manifest = {
        "selection": {"split_strategy": "stratified_runtime", "seed": seed},
        "problems": {
            problem_name: {
                "splits": {"train": items(train), "validation": items(validation), "test": items(test)},
                "audit": {"passed": True},
            }
        },
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    manifest["content_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path
