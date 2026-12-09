"""One search iteration on a toy problem, with the real solver and a mock LLM."""

import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from reformulation.config import (
    ContextConfig,
    EvaluationConfig,
    ExperimentConfig,
    LLMConfig,
    LoggingConfig,
    ProblemConfig,
    SelectionConfig,
)
from reformulation.providers.factory import MockProvider
from reformulation.search import run_search
from reformulation.types import LLMExchange

from ._split_manifest_support import write_split_manifest

BASELINE_CODE = textwrap.dedent(
    """
    from cpmpy import *

    def build_model(data):
        x = intvar(0, 10, name="x")
        model = Model(x == data["target"])
        def extractor():
            return {"x": x.value()}
        return model, extractor
    """
)

SPLITS = {"train": 3, "validation": 4, "test": 5}  # split -> the value x must take


def answer(code: str) -> LLMExchange:
    return LLMExchange(
        provider="mock",
        model="mock-model",
        messages=[],
        content=f"## Rationale\nKeep the model as it is.\n\n## Final Model\n```python\n{code.strip()}\n```",
        reasoning=None,
        finish_reason="stop",
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        requested_params={},
        effective_params={},
        raw_payload={"mock": True},
    )


def toy_config(tmp: Path) -> ExperimentConfig:
    problem_dir = tmp / "toy"
    problem_dir.mkdir()
    (problem_dir / "model.py").write_text(BASELINE_CODE, encoding="utf-8")
    (problem_dir / "instance_parser.py").write_text("def parse_instance(raw):\n    return raw\n", encoding="utf-8")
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
        for split, target in SPLITS.items()
    ]
    (problem_dir / "cpmpy_instances_ortools.json").write_text(json.dumps(rows), encoding="utf-8")
    manifest_path = write_split_manifest(
        tmp / "split.json",
        problem_name="toy",
        **{split: [(f"{split}.param", 0.01, 1)] for split in SPLITS},
    )
    return ExperimentConfig(
        problem=ProblemConfig(
            problem_dir=str(problem_dir), solver_name="ortools", experiment_name="toy_search", max_iterations=1
        ),
        llm=LLMConfig(provider="openai", model="mock-model", api_key_env="UNUSED"),
        selection=SelectionConfig(
            split_manifest_path=str(manifest_path),
            min_baseline_time_s=0.0,
            bin_count=1,
            train_per_bin=1,
            val_per_bin=1,
            test_per_bin=1,
        ),
        evaluation=EvaluationConfig(
            iteration_timeout_multiplier=2.0, per_instance_timeout_s=5, semantic_check_timeout_s=5
        ),
        context=ContextConfig(retention_strategy="walk"),
        logging=LoggingConfig(root_dir=str(tmp / "logs")),
    )


class SearchRunTests(unittest.TestCase):
    def test_valid_candidate_is_evaluated_and_the_run_folder_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_search(toy_config(Path(tmp)), provider=MockProvider([answer(BASELINE_CODE)]))
            run_dir = Path(summary["run_dir"])
            status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
            for name in (
                "config.json",
                "baseline_summary.json",
                "train_summary.json",
                "val_summary.json",
                "test_summary.json",
                "candidates/iter_001_candidate.json",
                "evaluations/iter_001_summary.json",
            ):
                self.assertTrue((run_dir / name).is_file(), name)

        self.assertEqual(status["state"], "completed")
        self.assertIsNone(summary["stopped_early_reason"])
        self.assertEqual(summary["best_valid_iteration"], 1)
        self.assertEqual(len(summary["iterations"]), 1)
        self.assertEqual(summary["iterations"][0]["validity_label"], "valid")

    def test_candidate_with_another_solution_set_is_rejected(self) -> None:
        wrong = BASELINE_CODE.replace('x == data["target"]', 'x == data["target"] + 1')
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_search(toy_config(Path(tmp)), provider=MockProvider([answer(wrong)]))

        self.assertIsNone(summary["best_valid_iteration"])
        self.assertNotEqual(summary["iterations"][0]["validity_label"], "valid")
        self.assertEqual(summary["val_summary"]["val_selected_label"], "baseline")


if __name__ == "__main__":
    unittest.main()
