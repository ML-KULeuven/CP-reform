"""Parsing, injection, portfolio selection, prompts and feedback of the StreamLLM search."""

import json
import unittest

from reformulation.prompting import CPMPY_DOCUMENTATION
from streamllm_baseline.evaluation import Outcome, feedback_category, retained_times
from streamllm_baseline.injection import StreamlinerSyntaxError, inject_streamliner
from streamllm_baseline.parsing import StreamlinerParseError, parse_streamliners
from streamllm_baseline.portfolio import portfolio_score, replace_portfolio_member, select_portfolio
from streamllm_baseline.prompting import BASE_PROMPT, assistant_json, feedback_text, fresh_messages
from streamllm_baseline.run import SearchState

BASELINE = """import cpmpy as cp
def build_model(data):
    x = cp.intvar(0, 3, name='x')
    model = cp.Model(x >= 0)
    def extractor():
        return {'x': int(x.value())}
    return model, extractor
"""

FIVE_STREAMLINERS = ["x > 0", "x < 3", "x != 2", "x == 1", "x >= 0"]


def solved(instance_id: str, time_s: float) -> Outcome:
    return Outcome(instance_id, "solved", time_s, 11.0, True)


def failed(instance_id: str, status: str, error: str | None = None) -> Outcome:
    return Outcome(instance_id, status, 11.0, 11.0, False if status == "invalid_witness" else None, error)


class ParsingTests(unittest.TestCase):
    def test_answer_with_text_around_the_json_object_is_read(self) -> None:
        answer = "Here they are:\n```json\n" + assistant_json(FIVE_STREAMLINERS) + "\n```"
        self.assertEqual(parse_streamliners(answer), FIVE_STREAMLINERS)

    def test_answer_must_have_exactly_the_five_keys(self) -> None:
        for answer in (
            '{"streamliner_1": "x > 0"}',
            assistant_json(FIVE_STREAMLINERS + ["x <= 3"]),
            assistant_json(FIVE_STREAMLINERS[:4] + [" "]),
            "no JSON here",
        ):
            with self.assertRaises(StreamlinerParseError):
                parse_streamliners(answer)


class InjectionTests(unittest.TestCase):
    def test_streamliner_is_added_to_the_model_before_the_extractor(self) -> None:
        generated = inject_streamliner(BASELINE, "x <= 2")
        self.assertIn("model += [x <= 2]", generated)
        self.assertLess(generated.index("model += [x <= 2]"), generated.index("def extractor"))

    def test_statements_other_than_one_added_constraint_are_rejected(self) -> None:
        for streamliner in (
            "model = cp.Model()",
            "import os",
            "model += [__import__('os')]",
            "model += [model.constraints.clear()]",
        ):
            with self.assertRaises(StreamlinerSyntaxError):
                inject_streamliner(BASELINE, streamliner)


class PortfolioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = {"a": 10.0, "b": 10.0}
        self.times = {
            "left": {"a": 1.0, "b": 10.0},
            "right": {"a": 10.0, "b": 1.0},
            "weak": {"a": 8.0, "b": 8.0},
            "bad": {"a": 10.0, "b": 10.0},
        }

    def test_portfolio_is_the_set_that_saves_the_most_time(self) -> None:
        self.assertEqual(select_portfolio(self.times, self.baseline, 2), ("left", "right"))
        self.assertEqual(select_portfolio(self.times, self.baseline, 3), ("left", "right", "weak"))

    def test_score_takes_the_fastest_member_on_each_instance(self) -> None:
        self.assertEqual(portfolio_score(("left", "right"), self.times, self.baseline), 18.0)
        self.assertEqual(portfolio_score(("weak", "bad"), self.times, self.baseline), 4.0)
        self.assertEqual(portfolio_score((), self.times, self.baseline), 0.0)

    def test_member_can_be_renamed(self) -> None:
        self.assertEqual(
            replace_portfolio_member(("first", "second", "third"), "second", "replacement"),
            ("first", "replacement", "third"),
        )


class RetentionTests(unittest.TestCase):
    def test_streamliner_that_solves_one_instance_is_retained_with_baseline_times_elsewhere(self) -> None:
        outcomes = [solved("a", 4.0), failed("b", "unsatisfiable"), failed("c", "invalid_witness")]
        self.assertEqual(
            retained_times(outcomes, {"a": 10.0, "b": 20.0, "c": 30.0}), {"a": 4.0, "b": 20.0, "c": 30.0}
        )

    def test_streamliner_that_solves_no_instance_is_dropped(self) -> None:
        outcomes = [failed("a", "timeout"), failed("b", "invalid_witness")]
        self.assertIsNone(retained_times(outcomes, {"a": 10.0, "b": 20.0}))

    def test_streamliner_proposed_again_replaces_its_earlier_evaluation(self) -> None:
        state = SearchState()
        self.assertIsNone(state.retain("call_001_streamliner_1", "x <= 2", {"a": 4.0}))
        self.assertIsNone(state.retain("call_001_streamliner_2", "x <= 1", {"a": 5.0}))
        state.incumbents.append(("call_001_streamliner_1", "call_001_streamliner_2"))

        replaced = state.retain("call_002_streamliner_3", "x <= 2", {"a": 6.0})

        self.assertEqual(replaced, "call_001_streamliner_1")
        self.assertEqual(
            state.retained, {"call_001_streamliner_2": {"a": 5.0}, "call_002_streamliner_3": {"a": 6.0}}
        )
        self.assertEqual(state.incumbents, [("call_002_streamliner_3", "call_001_streamliner_2")])


class PromptTests(unittest.TestCase):
    def test_prompt_has_the_streamllm_instructions_and_the_cpmpy_documentation(self) -> None:
        for text in (
            "Objective: Analyze the given CPMpy code and suggest five additional constraints",
            "As a response, you will get feedback for each constraint",
            "Use the information provided in the previous step to generate five new",
            "Creativity: You're encouraged to be innovative",
            "not Python statements such as `for i in range(n): model += ...`",
            "cp.AllDifferent",
        ):
            self.assertIn(text, BASE_PROMPT)
        self.assertTrue(BASE_PROMPT.endswith(CPMPY_DOCUMENTATION))

    def test_conversation_starts_with_the_instructions_and_the_baseline(self) -> None:
        self.assertEqual(
            fresh_messages(BASELINE),
            [{"role": "system", "content": BASE_PROMPT}, {"role": "user", "content": BASELINE}],
        )

    def test_answer_is_shown_back_as_the_json_object_of_the_instructions(self) -> None:
        self.assertEqual(
            json.loads(assistant_json(FIVE_STREAMLINERS)),
            {f"streamliner_{index}": text for index, text in enumerate(FIVE_STREAMLINERS, 1)},
        )

    def test_feedback_reports_one_result_per_streamliner(self) -> None:
        text = feedback_text(["improvement", "all instances are unsatisfiable"])
        self.assertIn("- streamliner_1: improvement.", text)
        self.assertIn("- streamliner_2: all instances are unsatisfiable.", text)

    def test_feedback_category_of_a_streamliner(self) -> None:
        cases = [
            ([solved("a", 4.0), failed("b", "timeout")], "improvement"),
            ([failed("a", "unsatisfiable"), failed("b", "unsatisfiable")], "all instances are unsatisfiable"),
            ([failed("a", "unsatisfiable"), failed("b", "timeout")], "worse than original encoding"),
            ([solved("a", 4.0), failed("b", "error", "NameError: z")], "error: NameError: z"),
            ([solved("a", 4.0), failed("b", "invalid_witness")], "error: invalid_witness"),
        ]
        for outcomes, category in cases:
            with self.subTest(category=category):
                self.assertEqual(feedback_category(outcomes), category)


if __name__ == "__main__":
    unittest.main()
