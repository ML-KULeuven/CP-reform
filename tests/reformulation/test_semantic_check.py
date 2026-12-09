import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from reformulation.semantic_check import verify_solution_with_baseline_code


BASELINE_CODE = textwrap.dedent(
    """
    import cpmpy as cp

    def build_model(data):
        x = cp.intvar(0, 10, name="x")
        seq = cp.intvar(0, 5, shape=2, name="seq")
        model = cp.Model(
            x == data["x_target"],
            seq[0] == data["seq_target"][0],
            seq[1] == data["seq_target"][1],
        )
        def extractor():
            return {"x": x.value(), "seq": seq.value().tolist()}
        return model, extractor
    """
)

INSTANCE = {"x_target": 3, "seq_target": [1, 2]}


class SemanticCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inline_env = patch.dict(os.environ, {"REFORMULATION_INLINE_SUBPROCESS": "1"})
        self.inline_env.start()
        self.addCleanup(self.inline_env.stop)

    def test_valid_solution_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok, reason = verify_solution_with_baseline_code(
                baseline_code=BASELINE_CODE,
                instance=INSTANCE,
                solution={"x": 3, "seq": [1, 2]},
                solver_name="ortools",
                timeout_s=5,
                temp_dir=Path(tmp),
                tag="valid",
            )
        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_non_dict_solution_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok, reason = verify_solution_with_baseline_code(
                baseline_code=BASELINE_CODE,
                instance=INSTANCE,
                solution=[1, 2, 3],
                solver_name="ortools",
                timeout_s=5,
                temp_dir=Path(tmp),
                tag="nondict",
            )
        self.assertFalse(ok)
        self.assertIn("must be a dict", reason)

    def test_missing_key_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok, reason = verify_solution_with_baseline_code(
                baseline_code=BASELINE_CODE,
                instance=INSTANCE,
                solution={"x": 3},
                solver_name="ortools",
                timeout_s=5,
                temp_dir=Path(tmp),
                tag="missing-key",
            )
        self.assertFalse(ok)
        self.assertIn("missing keys", reason)

    def test_incompatible_container_type_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok, reason = verify_solution_with_baseline_code(
                baseline_code=BASELINE_CODE,
                instance=INSTANCE,
                solution={"x": 3, "seq": 99},
                solver_name="ortools",
                timeout_s=5,
                temp_dir=Path(tmp),
                tag="wrong-type",
            )
        self.assertFalse(ok)
        self.assertIn("value type mismatch", reason)


if __name__ == "__main__":
    unittest.main()

