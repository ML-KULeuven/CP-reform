import unittest

from reformulation.config import SelectionConfig
from reformulation.selection import InstanceSelector
from reformulation.types import InstanceRecord


def make_record(index: int, time_s: float) -> InstanceRecord:
    return InstanceRecord(
        instance_id=f"inst_{index}",
        source_entry_name=f"entry_{index:03d}",
        baseline_time_s=time_s,
        payload={"idx": index},
        raw_row={
            "baseline_time_s": time_s,
            "baseline_solved": True,
            "source_entry_name": f"entry_{index:03d}",
        },
    )


class SelectionTests(unittest.TestCase):
    def test_unknown_split_strategy_is_rejected(self) -> None:
        pool = [make_record(1, 1.0)]
        cfg = SelectionConfig(split_strategy="paired_median")
        with self.assertRaises(ValueError):
            InstanceSelector().select_plan(pool, cfg)

    def test_stratified_runtime_samples_every_bin(self) -> None:
        pool = [make_record(i, float(i)) for i in range(1, 51)]
        pool[0].raw_row["baseline_solved"] = False
        cfg = SelectionConfig(
            split_strategy="stratified_runtime",
            min_baseline_time_s=1.0,
            max_baseline_time_s=40.0,
            bin_count=8,
            seed=42,
            train_per_bin=1,
            val_per_bin=1,
            test_per_bin=2,
        )
        first = InstanceSelector().select_plan(pool, cfg)
        second = InstanceSelector().select_plan(pool, cfg)
        self.assertEqual(first.total_available_instances, 39)
        self.assertEqual(first.id_region_count, 39)
        self.assertEqual(first.actual_train_count, 8)
        self.assertEqual(first.actual_val_count, 8)
        self.assertEqual(first.actual_test_count, 16)
        self.assertTrue(first.supports_full_pairing)
        selected = (
            first.train_instances + first.val_instances + first.test_instances
        )
        self.assertEqual(
            len(selected),
            len({item.source_entry_name for item in selected}),
        )
        self.assertEqual(
            [item.source_entry_name for item in first.train_instances],
            [item.source_entry_name for item in second.train_instances],
        )
        for bin_index in range(1, 9):
            self.assertEqual(
                sum(item.selection_bin_index == bin_index for item in first.train_instances),
                1,
            )
            self.assertEqual(
                sum(item.selection_bin_index == bin_index for item in first.val_instances),
                1,
            )
            self.assertEqual(
                sum(item.selection_bin_index == bin_index for item in first.test_instances),
                2,
            )


if __name__ == "__main__":
    unittest.main()
