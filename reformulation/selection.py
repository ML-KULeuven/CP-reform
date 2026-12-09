"""Choose the train, validation and test instances of a problem.

The paper's runs read a fixed split from a manifest file
(`instance_splits/aaai27_runtime_stratified_seed42.json`). The manifest was
drawn with the procedure below: keep the instances whose baseline runtime is in
the configured range, sort them by runtime, cut them into equal-frequency bins,
and sample train, validation and test instances from every bin.
"""

import hashlib
import json
import random
from dataclasses import replace

from .config import SelectionConfig
from .types import InstanceRecord, SelectionPlan
from .utils import resolve_path


class InstanceSelector:
    def select_plan(self, pool: list[InstanceRecord], cfg: SelectionConfig) -> SelectionPlan:
        if cfg.split_manifest_path:
            return _split_from_manifest(pool, cfg)
        if cfg.split_strategy == "stratified_runtime":
            return _split_by_runtime_bins(pool, cfg)
        raise ValueError(f"Unsupported selection.split_strategy: {cfg.split_strategy!r}")


def _eligible(pool: list[InstanceRecord], cfg: SelectionConfig) -> list[InstanceRecord]:
    """Instances the baseline solved within the configured runtime range."""
    return [
        item
        for item in pool
        if item.raw_row.get("baseline_solved", True)
        and item.baseline_time_s >= cfg.min_baseline_time_s
        and (cfg.max_baseline_time_s is None or item.baseline_time_s <= cfg.max_baseline_time_s)
    ]


def _split_from_manifest(pool: list[InstanceRecord], cfg: SelectionConfig) -> SelectionPlan:
    manifest = json.loads(resolve_path(cfg.split_manifest_path).read_text(encoding="utf-8"))
    content = {key: value for key, value in manifest.items() if key != "content_sha256"}
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    actual_hash = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    if manifest.get("content_sha256") != actual_hash:
        raise ValueError(
            f"Split manifest content hash mismatch: expected {manifest.get('content_sha256')}, got {actual_hash}"
        )
    if manifest["selection"]["split_strategy"] != cfg.split_strategy:
        raise ValueError("Split manifest strategy does not match selection.split_strategy")
    if int(manifest["selection"]["seed"]) != int(cfg.seed):
        raise ValueError("Split manifest seed does not match selection.seed")

    # The manifest covers all problems: take the one whose instances are in this pool.
    by_source = {item.source_entry_name: item for item in pool}
    matching = []
    for problem in manifest["problems"].values():
        names = {item["source_entry_name"] for items in problem["splits"].values() for item in items}
        if names and names <= by_source.keys():
            matching.append(problem)
    if len(matching) != 1:
        raise ValueError(
            f"Expected exactly one split-manifest problem to match the instance pool; found {len(matching)}"
        )
    problem = matching[0]

    def split(name: str) -> list[InstanceRecord]:
        records = []
        for item in problem["splits"].get(name, []):
            record = by_source[item["source_entry_name"]]
            if float(record.baseline_time_s) != float(item["baseline_time_s"]):
                raise ValueError(
                    f"Split manifest runtime mismatch for {record.source_entry_name}: "
                    f"{item['baseline_time_s']} != {record.baseline_time_s}"
                )
            records.append(_with_bin(record, int(item["selection_bin_index"])))
        return records

    train, val, test = split("train"), split("validation"), split("test")
    selected = {item.source_entry_name for item in train + val + test}
    eligible = _eligible(pool, cfg)
    return SelectionPlan(
        train_instances=train,
        val_instances=val,
        test_instances=test,
        unassigned_instances=[item for item in eligible if item.source_entry_name not in selected],
        requested_train_count=len(train),
        actual_train_count=len(train),
        actual_val_count=len(val),
        actual_test_count=len(test),
        total_available_instances=len(eligible),
        raw_total_available_instances=len(pool),
        min_baseline_time_s=float(cfg.min_baseline_time_s),
        max_baseline_time_s=cfg.max_baseline_time_s,
        split_strategy=cfg.split_strategy,
        selection_seed=int(cfg.seed),
        supports_full_pairing=bool((problem.get("audit") or {}).get("passed")),
    )


def _split_by_runtime_bins(pool: list[InstanceRecord], cfg: SelectionConfig) -> SelectionPlan:
    ordered = sorted(_eligible(pool, cfg), key=lambda item: (item.baseline_time_s, item.source_entry_name))
    count = len(ordered)
    bins = [ordered[count * i // cfg.bin_count : count * (i + 1) // cfg.bin_count] for i in range(cfg.bin_count)]
    fingerprint = hashlib.sha256("\n".join(item.source_entry_name for item in ordered).encode("utf-8")).hexdigest()
    per_bin = cfg.train_per_bin + cfg.val_per_bin + cfg.test_per_bin
    val_start = cfg.train_per_bin
    test_start = val_start + cfg.val_per_bin

    train: list[InstanceRecord] = []
    val: list[InstanceRecord] = []
    test: list[InstanceRecord] = []
    for bin_index, members in enumerate(bins, start=1):
        if len(members) < per_bin:
            continue
        rng = random.Random(f"{int(cfg.seed)}:{fingerprint}:all:{bin_index}")
        sampled = [_with_bin(item, bin_index) for item in rng.sample(members, per_bin)]
        train += sampled[:val_start]
        val += sampled[val_start:test_start]
        test += sampled[test_start:]

    selected = {item.source_entry_name for item in train + val + test}
    return SelectionPlan(
        train_instances=train,
        val_instances=val,
        test_instances=test,
        unassigned_instances=[item for item in ordered if item.source_entry_name not in selected],
        requested_train_count=cfg.bin_count * cfg.train_per_bin,
        actual_train_count=len(train),
        actual_val_count=len(val),
        actual_test_count=len(test),
        total_available_instances=count,
        raw_total_available_instances=len(pool),
        min_baseline_time_s=float(cfg.min_baseline_time_s),
        max_baseline_time_s=cfg.max_baseline_time_s,
        split_strategy=cfg.split_strategy,
        selection_seed=int(cfg.seed),
        supports_full_pairing=len(train + val + test) == cfg.bin_count * per_bin,
        id_region_count=count,
    )


def _with_bin(item: InstanceRecord, bin_index: int) -> InstanceRecord:
    return replace(item, payload=dict(item.payload), raw_row=dict(item.raw_row), selection_bin_index=bin_index)
