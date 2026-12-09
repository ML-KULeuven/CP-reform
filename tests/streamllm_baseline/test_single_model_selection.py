"""The steps of the single-model selection that need no solver."""

import tempfile
import unittest
from pathlib import Path

from streamllm_baseline.single_model_selection import (
    _prepare_output_root,
    build_test_metrics,
    choose_validation_winner,
    reconstruct_singleton_incumbents,
    singleton_utility,
    summarize_outcomes,
)

BASELINE_TIMES = {"a": 10.0, "b": 10.0}


def outcome(instance_id: str, status: str, time_s: float, witness_valid: bool | None = None) -> dict:
    return {
        "instance_id": instance_id,
        "status": status,
        "time_s": time_s,
        "cap_s": 10.0,
        "witness_valid": witness_valid,
        "error": None,
    }


def evaluation(time_on_a: float, replaces: str | None = None) -> dict:
    """A retained streamliner that solves instance `a` and times out on `b`."""
    return {
        "parse_status": "accepted",
        "outcomes": [outcome("a", "solved", time_on_a, True), outcome("b", "timeout", 10.0)],
        "retained": True,
        "replaces_retained_candidate": replaces,
    }


def entry(identifier: str, total_time_s: float | None, is_baseline: bool = False) -> dict:
    return {
        "identifier": identifier,
        "is_baseline": is_baseline,
        "eligible": total_time_s is not None,
        "total_time_s": total_time_s,
    }


class IncumbentTests(unittest.TestCase):
    def test_utility_counts_only_time_saved_with_a_correct_answer(self) -> None:
        outcomes = [outcome("a", "solved", 4.0, True), outcome("b", "unsatisfiable", 10.0)]
        self.assertEqual(singleton_utility(outcomes, BASELINE_TIMES), 6.0)
        outcomes = [outcome("a", "invalid_witness", 4.0, False), outcome("b", "solved", 12.0, True)]
        self.assertEqual(singleton_utility(outcomes, BASELINE_TIMES), 0.0)

    def test_incumbent_must_save_more_than_every_earlier_streamliner(self) -> None:
        evaluations = [
            ("call_002_streamliner_1", evaluation(5.0)),
            ("call_001_streamliner_1", evaluation(8.0)),
            ("call_001_streamliner_2", evaluation(8.0)),
            ("call_002_streamliner_2", {"parse_status": "injection_rejected", "outcomes": [], "retained": False}),
        ]
        incumbents, best_utility = reconstruct_singleton_incumbents(evaluations, BASELINE_TIMES)
        self.assertEqual(
            [item["identifier"] for item in incumbents], ["call_001_streamliner_1", "call_002_streamliner_1"]
        )
        self.assertEqual([item["utility_saved_s"] for item in incumbents], [2.0, 5.0])
        self.assertEqual(best_utility, 5.0)

    def test_streamliner_proposed_again_stays_one_incumbent_under_its_new_id(self) -> None:
        evaluations = [
            ("call_001_streamliner_1", evaluation(8.0)),
            ("call_002_streamliner_1", evaluation(5.0, replaces="call_001_streamliner_1")),
        ]
        incumbents, best_utility = reconstruct_singleton_incumbents(evaluations, BASELINE_TIMES)
        self.assertEqual(len(incumbents), 1)
        incumbent = incumbents[0]
        self.assertEqual(incumbent["identifier"], "call_002_streamliner_1")
        self.assertEqual(incumbent["call_index"], 1)
        self.assertEqual(incumbent["replacement_history"], ["call_002_streamliner_1"])
        self.assertEqual(incumbent["utility_saved_s"], 2.0)
        self.assertEqual(incumbent["max_observed_utility_saved_s"], 5.0)
        self.assertTrue(incumbent["strict_threshold_updated_by_replacement"])
        self.assertEqual(best_utility, 5.0)


class ValidationTests(unittest.TestCase):
    def test_model_is_eligible_when_it_solves_every_instance_with_a_correct_answer(self) -> None:
        summary = summarize_outcomes([outcome("a", "solved", 2.0, True), outcome("b", "solved", 3.0, True)])
        self.assertTrue(summary["eligible"])
        self.assertEqual(summary["total_time_s"], 5.0)
        self.assertEqual(summary["outcome_counts"], {"solved": 2})

        summary = summarize_outcomes([outcome("a", "solved", 2.0, True), outcome("b", "unsatisfiable", 10.0)])
        self.assertFalse(summary["eligible"])
        self.assertIsNone(summary["total_time_s"])
        self.assertEqual(summary["false_unsat_count"], 1)

    def test_fastest_eligible_model_is_selected_and_the_baseline_wins_a_tie(self) -> None:
        baseline = entry("baseline", 10.0, is_baseline=True)
        failing = entry("call_001_streamliner_1", None)
        self.assertEqual(
            choose_validation_winner([failing, entry("call_001_streamliner_2", 10.0), baseline])["identifier"],
            "baseline",
        )
        self.assertEqual(
            choose_validation_winner([baseline, failing, entry("call_001_streamliner_2", 9.0)])["identifier"],
            "call_001_streamliner_2",
        )


class SpeedupTests(unittest.TestCase):
    def test_speedup_is_the_baseline_runtime_over_the_runtime_of_the_selected_model(self) -> None:
        outcomes = [outcome("a", "solved", 2.0, True), outcome("b", "solved", 6.0, True)]
        metrics = build_test_metrics("call_001_streamliner_1", False, outcomes, baseline_total_time_s=20.0)
        self.assertTrue(metrics["test_valid"])
        self.assertEqual(metrics["selected_test_total_time_s"], 8.0)
        self.assertEqual(metrics["raw_test_speedup"], 2.5)
        self.assertEqual(metrics["effective_test_speedup"], 2.5)

    def test_selected_baseline_has_speedup_one(self) -> None:
        outcomes = [outcome("a", "solved", 9.0, True), outcome("b", "solved", 11.0, True)]
        metrics = build_test_metrics("baseline", True, outcomes, baseline_total_time_s=20.0)
        self.assertEqual(metrics["effective_test_speedup"], 1.0)

    def test_false_unsat_on_a_test_instance_gives_speedup_one_half(self) -> None:
        outcomes = [outcome("a", "solved", 2.0, True), outcome("b", "unsatisfiable", 10.0)]
        metrics = build_test_metrics("call_001_streamliner_1", False, outcomes, baseline_total_time_s=20.0)
        self.assertFalse(metrics["test_valid"])
        self.assertIsNone(metrics["raw_test_speedup"])
        self.assertEqual(metrics["effective_test_speedup"], 0.5)
        self.assertEqual(metrics["test_false_unsat_count"], 1)
        self.assertEqual(metrics["test_timeout_count"], 0)

    def test_timeouts_and_wrong_answers_are_counted_separately(self) -> None:
        outcomes = [outcome("a", "timeout", 10.0), outcome("b", "invalid_witness", 3.0, False)]
        metrics = build_test_metrics("call_001_streamliner_1", False, outcomes, baseline_total_time_s=20.0)
        self.assertEqual(metrics["effective_test_speedup"], 0.5)
        self.assertEqual(metrics["test_false_unsat_count"], 0)
        self.assertEqual(metrics["test_timeout_count"], 1)
        self.assertEqual(metrics["test_invalid_witness_count"], 1)


class OutputFolderTests(unittest.TestCase):
    def test_output_folder_must_be_new_and_outside_the_search_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            with self.assertRaises(ValueError):
                _prepare_output_root(source, source / "derived")
            output = Path(tmp) / "derived"
            _prepare_output_root(source, output)
            self.assertTrue(output.is_dir())
            with self.assertRaises(FileExistsError):
                _prepare_output_root(source, output)


if __name__ == "__main__":
    unittest.main()
