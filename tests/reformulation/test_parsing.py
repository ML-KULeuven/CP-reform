import unittest

from reformulation.parsing import parse_answer
from reformulation.types import LLMExchange


def make_exchange(content: str, reasoning: str | None = None) -> LLMExchange:
    return LLMExchange(
        provider="mock",
        model="mock-model",
        messages=[],
        content=content,
        reasoning=reasoning,
        finish_reason="stop",
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        requested_params={},
        effective_params={},
        raw_payload={},
    )


class ParsingTests(unittest.TestCase):
    def test_rationale_section_is_extracted(self) -> None:
        exchange = make_exchange("## Rationale\nstep by step\n\n## Final Model\n```python\nx = 1\n```")
        answer = parse_answer(exchange)
        self.assertEqual(answer.parse_status, "ok")
        self.assertEqual(answer.reasoning_text, "step by step")
        self.assertEqual(answer.reasoning_source, "visible_rationale")
        self.assertEqual(answer.code_block, "x = 1")

    def test_text_before_final_model_section_is_the_rationale(self) -> None:
        exchange = make_exchange("Some reasoning\n\n## Final Model\n```python\nx = 1\n```")
        answer = parse_answer(exchange)
        self.assertEqual(answer.parse_status, "ok")
        self.assertEqual(answer.code_block, "x = 1")
        self.assertEqual(answer.reasoning_text, "Some reasoning")
        self.assertEqual(answer.reasoning_source, "visible_trace")

    def test_missing_code_block(self) -> None:
        answer = parse_answer(make_exchange("No code here"))
        self.assertEqual(answer.parse_status, "missing_code_block")
        self.assertIsNone(answer.code_block)

    def test_syntax_error_code_block(self) -> None:
        answer = parse_answer(make_exchange("```python\nfor\n```"))
        self.assertEqual(answer.parse_status, "syntax_error")
        self.assertIn("SyntaxError", answer.parse_error)

    def test_provider_reasoning_takes_priority(self) -> None:
        answer = parse_answer(make_exchange("```python\nx = 1\n```", reasoning="provider trace"))
        self.assertEqual(answer.reasoning_text, "provider trace")
        self.assertEqual(answer.reasoning_source, "provider_reasoning")

    def test_visible_rationale_takes_priority_over_provider_reasoning(self) -> None:
        exchange = make_exchange(
            "## Rationale\nvisible rationale\n\n## Final Model\n```python\nx = 1\n```",
            reasoning="provider trace",
        )
        answer = parse_answer(exchange)
        self.assertEqual(answer.reasoning_text, "visible rationale")
        self.assertEqual(answer.reasoning_source, "visible_rationale")

    def test_visible_rationale_without_final_model_heading_takes_priority_over_provider_reasoning(self) -> None:
        exchange = make_exchange(
            "## Rationale\nvisible rationale\n\n```python\nx = 1\n```",
            reasoning="provider trace",
        )
        answer = parse_answer(exchange)
        self.assertEqual(answer.parse_status, "ok")
        self.assertEqual(answer.reasoning_text, "visible rationale")
        self.assertEqual(answer.reasoning_source, "visible_rationale")
        self.assertEqual(answer.code_block, "x = 1")

    def test_last_fenced_code_block_is_used(self) -> None:
        exchange = make_exchange(
            "ignore\n```python\nx = 1\n```\nthen another\n```python\ny = 2\n```"
        )
        answer = parse_answer(exchange)
        self.assertEqual(answer.code_block, "y = 2")

    def test_last_fenced_block_is_used_even_when_not_marked_python(self) -> None:
        exchange = make_exchange("```python\nx = 1\n```\nthen\n```\ny = 2\n```")
        answer = parse_answer(exchange)
        self.assertEqual(answer.parse_status, "ok")
        self.assertEqual(answer.code_block, "y = 2")

    def test_final_model_section_takes_priority_over_reasoning_examples(self) -> None:
        exchange = make_exchange(
            "A sketch:\n"
            "```python\n"
            "# partial example\n"
            "    x = 1\n"
            "```\n\n"
            "## Final Model\n"
            "```python\n"
            "def build_model(data):\n"
            "    return data\n"
            "```"
        )
        answer = parse_answer(exchange)
        self.assertEqual(answer.parse_status, "ok")
        self.assertEqual(answer.code_block, "def build_model(data):\n    return data")

    def test_cpmpy_model_and_reasoning_trace_headings_are_accepted(self) -> None:
        exchange = make_exchange("## Reasoning Trace\na trace\n\n## CPMpy Model\n```python\nx = 1\n```")
        answer = parse_answer(exchange)
        self.assertEqual(answer.parse_status, "ok")
        self.assertEqual(answer.reasoning_text, "a trace")
        self.assertEqual(answer.code_block, "x = 1")

    def test_non_python_fenced_block_is_used_as_fallback(self) -> None:
        exchange = make_exchange("```text\nx = 1\n```")
        answer = parse_answer(exchange)
        self.assertEqual(answer.parse_status, "ok")
        self.assertEqual(answer.code_block, "x = 1")


if __name__ == "__main__":
    unittest.main()
