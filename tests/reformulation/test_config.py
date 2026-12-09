import json
import tempfile
import unittest
from pathlib import Path

from reformulation.config import load_experiment_config

REPO_ROOT = Path(__file__).resolve().parents[2]

BASE_PAYLOAD = {
    "problem": {
        "problem_dir": "data/csplib-prob001-car-sequencing",
        "solver_name": "ortools",
        "experiment_name": "demo",
        "max_iterations": 5,
    },
    "llm": {
        "provider": "deepseek",
        "model": "deepseek-v4-flash",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
}


def load(**sections):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps({**BASE_PAYLOAD, **sections}), encoding="utf-8")
        return load_experiment_config(path)


class ConfigTests(unittest.TestCase):
    def test_defaults(self) -> None:
        config = load()
        self.assertEqual(config.problem.max_iterations, 5)
        self.assertEqual(config.selection.bin_count, 10)
        self.assertEqual(config.selection.min_baseline_time_s, 2.0)
        self.assertEqual(config.selection.split_strategy, "stratified_runtime")
        self.assertEqual(config.context.retention_strategy, "walk")
        self.assertEqual(config.context.retention_x, 1)
        self.assertEqual(config.context.retention_y, 0)
        self.assertIsNone(config.llm.max_output_tokens)
        self.assertIsNone(config.llm.context_window_tokens)
        self.assertIsNone(config.llm.cached_input_cost_per_million)
        self.assertEqual(config.llm.output_token_safety_margin, 1024)
        self.assertEqual(config.llm.max_output_token_fraction, 1.0)

    def test_counts_a_strategy_does_not_use_are_set_to_zero(self) -> None:
        cases = [
            ("sampling", 0, 0),
            ("walk", 5, 0),
            ("elitist", 5, 0),
            ("pdr", 5, 0),
            ("pdr_warmstart", 5, 0),
            ("eoh", 5, 0),
            ("eoh_feedback", 5, 0),
            ("walk+elitist", 5, 2),
            ("full_history", 0, 0),
        ]
        for strategy, expected_x, expected_y in cases:
            with self.subTest(strategy=strategy):
                config = load(context={"retention_strategy": strategy, "retention_x": 5, "retention_y": 2})
                self.assertEqual(config.context.retention_strategy, strategy)
                self.assertEqual(config.context.retention_x, expected_x)
                self.assertEqual(config.context.retention_y, expected_y)

    def test_hybrid_keeps_one_fastest_attempt_by_default(self) -> None:
        config = load(context={"retention_strategy": "walk+elitist", "retention_x": 1})
        self.assertEqual(config.context.retention_y, 1)

    def test_strategies_with_retained_attempts_need_a_positive_count(self) -> None:
        for strategy in ("walk", "elitist", "pdr", "pdr_warmstart", "eoh", "eoh_feedback"):
            with self.subTest(strategy=strategy):
                with self.assertRaisesRegex(ValueError, "retention_x must be >= 1"):
                    load(context={"retention_strategy": strategy, "retention_x": 0})

    def test_unknown_strategy_and_provider_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load(context={"retention_strategy": "random_walk"})
        with self.assertRaisesRegex(ValueError, "llm.provider"):
            load(llm={**BASE_PAYLOAD["llm"], "provider": "together"})

    @unittest.skipUnless(
        (REPO_ROOT / BASE_PAYLOAD["problem"]["problem_dir"] / "cpmpy_instances_ortools.json").exists(),
        "needs the instance files, see data/README.md",
    )
    def test_run_configs_of_the_paper_load(self) -> None:
        from reformulation.generate_matrix import generate_matrix_configs

        spec_paths = sorted((REPO_ROOT / "reformulation" / "experiment_specs").glob("*.json"))
        self.assertEqual(len(spec_paths), 3)
        spec = json.loads(spec_paths[0].read_text(encoding="utf-8"))
        spec["problem_dirs"] = spec["problem_dirs"][:1]
        spec["num_splits"] = len(spec["strategies"])
        with tempfile.TemporaryDirectory() as tmp:
            manifest = generate_matrix_configs(spec, Path(tmp), num_runs=1)
            self.assertEqual(manifest["config_count"], len(spec["strategies"]))
            self.assertEqual(manifest["skipped_problem_dirs"], [])
            for config_path in manifest["configs"]:
                config = load_experiment_config(Path(config_path))
                self.assertFalse(config.evaluation.adaptive_capping)
                self.assertEqual(config.problem.max_iterations, 100)


if __name__ == "__main__":
    unittest.main()
