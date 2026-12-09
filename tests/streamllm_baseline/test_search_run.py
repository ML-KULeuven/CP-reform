"""A StreamLLM search and the single-model selection on a toy problem.

The LLM answers are scripted. The solver is real, but the solve times are
fixed, so that the results do not depend on the machine.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reformulation.evaluation import _solve_candidate_once
from reformulation.providers.factory import MockProvider
from reformulation.types import LLMExchange
from streamllm_baseline.run import run
from streamllm_baseline.single_model_selection import evaluate_source_run, read_source_run

from ..reformulation._split_manifest_support import write_split_manifest

BASELINE_CODE = '''import cpmpy as cp


def build_model(data):
    x = cp.intvar(0, 20, name="x")
    y = cp.intvar(0, 20, name="y")
    model = cp.Model(x + y == data["target"])

    def extractor():
        return {"x": int(x.value()), "y": int(y.value())}

    return model, extractor
'''

BASELINE_TIME_S = 10.0
STREAMLINER_TIME_S = {"x <= 5": 4.0, "x <= 4": 12.0}  # 12 s is over the training limit of 11 s
FIRST_ANSWER = ["x <= 5", "x >= 30", "import os", "z <= 3", "x <= 4"]
FAST = "call_001_streamliner_1"


def solve_with_fixed_time(candidate_path, instance, solver_name, timeout_s, seed) -> dict:
    result = _solve_candidate_once(candidate_path, instance, solver_name, timeout_s, seed)
    if result["solved"]:
        code = Path(candidate_path).read_text(encoding="utf-8")
        times = [time_s for streamliner, time_s in STREAMLINER_TIME_S.items() if f"[{streamliner}]" in code]
        result["time_s"] = times[0] if times else BASELINE_TIME_S
    return result


def answer(content: str) -> LLMExchange:
    return LLMExchange(
        provider="mock",
        model="mock-model",
        messages=[],
        content=content,
        reasoning=None,
        finish_reason="stop",
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        requested_params={},
        effective_params={},
    )


def scripted_llm() -> MockProvider:
    streamliners = {f"streamliner_{index}": text for index, text in enumerate(FIRST_ANSWER, 1)}
    return MockProvider([answer(json.dumps(streamliners)), answer("I have no further ideas.")])


def write_toy_problem(tmp: Path, test_target: int = 7, **streamllm_settings) -> Path:
    """Write a problem with one instance per split and return the configuration of a search with two LLM calls."""
    targets = {"train": 9, "validation": 8, "test": test_target}
    problem_dir = tmp / "toy"
    problem_dir.mkdir()
    (problem_dir / "model.py").write_text(BASELINE_CODE, encoding="utf-8")
    rows = [
        {
            "filename": f"{split}.param",
            "source_entry_name": f"{split}.param",
            "baseline_solved": True,
            "baseline_time_s": 0.01,
            "baseline_solver_name": "ortools",
            "baseline_status": "OPTIMAL",
            "target": target,
        }
        for split, target in targets.items()
    ]
    (problem_dir / "cpmpy_instances_ortools.json").write_text(json.dumps(rows), encoding="utf-8")
    manifest_path = write_split_manifest(
        tmp / "split.json", problem_name="toy", **{split: [(f"{split}.param", 0.01, 1)] for split in targets}
    )
    config = {
        "problem": {
            "problem_dir": str(problem_dir),
            "solver_name": "ortools",
            "experiment_name": "toy_search",
            "max_iterations": 2,
        },
        "llm": {"provider": "openai", "model": "mock-model", "api_key_env": "TOY_API_KEY"},
        "selection": {
            "split_manifest_path": str(manifest_path),
            "min_baseline_time_s": 0.0,
            "bin_count": 1,
            "train_per_bin": 1,
            "val_per_bin": 1,
            "test_per_bin": 1,
        },
        "evaluation": {"per_instance_timeout_s": 30, "semantic_check_timeout_s": 30},
        "logging": {"root_dir": str(tmp / "logs")},
        "streamllm": {"call_count": 2, **streamllm_settings},
    }
    config_path = tmp / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class SearchRunTests(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            patch.dict(os.environ, {"REFORMULATION_INLINE_SUBPROCESS": "1", "TOY_API_KEY": "unused"}),
            patch("streamllm_baseline.run.load_dotenv"),
            patch("streamllm_baseline.evaluation._solve_candidate_once", solve_with_fixed_time),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_search_retains_the_fast_streamliner_and_the_selection_returns_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run(write_toy_problem(Path(tmp)), provider_override=scripted_llm())
            run_dir = Path(tmp) / "logs" / "toy_search" / "toy_run_01"
            evaluations = run_dir / "evaluations"
            first_call = [read_json(evaluations / f"call_001_streamliner_{k}_train.json") for k in range(1, 6)]
            second_call = read_json(evaluations / "call_002_streamliner_1_train.json")
            second_prompt = read_json(run_dir / "prompts" / "call_002_messages.json")
            self.assertEqual(read_json(run_dir / "summary.json")["primary_portfolio"], [FAST])
            self.assertEqual((run_dir / "streamliners" / f"{FAST}.txt").read_text(encoding="utf-8"), "x <= 5")

            source = read_source_run(run_dir)
            selection = evaluate_source_run(source, Path(tmp) / "single" / run_dir.name)
            self.assertTrue((Path(tmp) / "single" / run_dir.name / "test" / "selected.json").is_file())

        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["proposed_candidate_count"], 10)
        self.assertEqual(summary["injection_accepted_candidate_count"], 4)
        self.assertEqual(summary["retained_candidate_count"], 1)
        self.assertEqual(summary["strict_training_incumbents"], [(FAST,)])
        self.assertEqual(summary["baseline_times_s"]["train"], {"train.param": BASELINE_TIME_S})
        self.assertEqual(summary["test_primary_virtual_best_time_saved_s"], 6.0)
        self.assertIn(summary["test_portfolio_parallel"][0]["winner"], (FAST, "baseline"))

        self.assertEqual(
            [record["parse_status"] for record in first_call],
            ["accepted", "accepted", "injection_rejected", "accepted", "accepted"],
        )
        self.assertEqual([record["retained"] for record in first_call], [True, False, False, False, False])
        self.assertEqual(
            [[outcome["status"] for outcome in record["outcomes"]] for record in first_call],
            [["solved"], ["unsatisfiable"], [], ["error"], ["timeout"]],
        )
        self.assertEqual(first_call[0]["category"], "improvement")
        self.assertEqual(first_call[1]["category"], "all instances are unsatisfiable")
        self.assertEqual(first_call[4]["category"], "worse than original encoding")
        self.assertEqual(second_call["parse_status"], "response_rejected")
        self.assertEqual([message["role"] for message in second_prompt], ["system", "user", "assistant", "user"])
        self.assertIn("- streamliner_1: improvement.", second_prompt[3]["content"])

        self.assertEqual([incumbent["identifier"] for incumbent in source.incumbents], [FAST])
        self.assertEqual(selection["selected_model_id"], FAST)
        self.assertEqual(selection["effective_test_speedup"], 2.5)

    def test_selected_streamliner_that_is_unsatisfiable_on_a_test_instance_gets_speedup_one_half(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # With a target of 27, `x <= 5` leaves no value for y.
            summary = run(write_toy_problem(Path(tmp), test_target=27), provider_override=scripted_llm())
            run_dir = Path(tmp) / "logs" / "toy_search" / "toy_run_01"
            selection = evaluate_source_run(read_source_run(run_dir), Path(tmp) / "single" / run_dir.name)

        self.assertEqual(summary["primary_portfolio"], (FAST,))
        self.assertEqual(summary["test_primary_virtual_best_time_saved_s"], 0.0)
        self.assertEqual(summary["test_portfolio_parallel"][0]["winner"], "baseline")
        self.assertEqual(summary["baseline_rescue_fraction"], 1.0)
        self.assertEqual(selection["selected_model_id"], FAST)
        self.assertEqual(selection["test_false_unsat_count"], 1)
        self.assertEqual(selection["effective_test_speedup"], 0.5)

    def test_settings_other_than_those_of_streamllm_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = write_toy_problem(Path(tmp), portfolio_size=2)
            with self.assertRaises(ValueError):
                run(config_path, provider_override=scripted_llm())
            self.assertFalse((Path(tmp) / "logs").exists())

    def test_search_does_not_start_without_the_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = write_toy_problem(Path(tmp))
            with patch.dict(os.environ, {"TOY_API_KEY": ""}), self.assertRaises(RuntimeError):
                run(config_path, provider_override=scripted_llm())


if __name__ == "__main__":
    unittest.main()
