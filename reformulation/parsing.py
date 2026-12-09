"""Parse an LLM answer into a rationale and a candidate model.

The prompt asks for a `## Rationale` section followed by a `## Final Model`
section with one fenced Python block.
"""

import re

from .types import CandidateAnswer, LLMExchange
from .utils import stable_hash

PYTHON_BLOCK_RE = re.compile(r"```python\s*(.*?)```", re.IGNORECASE | re.DOTALL)
ANY_BLOCK_RE = re.compile(r"```(?:[\w+-]*)\s*(.*?)```", re.DOTALL)
MODEL_SECTION_RE = re.compile(r"^\s*##\s*(final model|cpmpy model)\s*$", re.IGNORECASE | re.MULTILINE)
FINAL_MODEL_HEADING_RE = re.compile(r"^\s*##\s*final model\s*$", re.IGNORECASE | re.MULTILINE)
RATIONALE_SECTION_RE = re.compile(r"^\s*##\s*rationale\s*$", re.IGNORECASE | re.MULTILINE)
REASONING_HEADING_RE = re.compile(r"^\s*##\s*reasoning trace\s*\n?", re.IGNORECASE)

# Where `CandidateAnswer.reasoning_text` came from. Text from the visible answer
# can be shown again in later prompts; the provider's hidden reasoning is not.
VISIBLE_REASONING_SOURCES = {"visible_rationale", "visible_trace", "content_prefix"}


def parse_answer(exchange: LLMExchange) -> CandidateAnswer:
    """Extract the rationale and the code block, and check that the code compiles."""
    final_text = exchange.content or ""
    reasoning_text, reasoning_source = _extract_reasoning(final_text, exchange.reasoning)
    code_block = _extract_code_block(final_text)
    parse_status, parse_error = "ok", None
    if code_block is None:
        parse_status, parse_error = "missing_code_block", "No fenced code block found in the LLM answer."
    else:
        try:
            compile(code_block, "<candidate_model>", "exec")
        except SyntaxError as exc:
            parse_status, parse_error = "syntax_error", f"SyntaxError: {exc}"
    return CandidateAnswer(
        parse_status=parse_status,
        final_text=final_text,
        reasoning_text=reasoning_text,
        reasoning_source=reasoning_source,
        code_block=code_block,
        model_id=stable_hash(code_block or final_text),
        parse_error=parse_error,
    )


def compose_answer_text(answer: CandidateAnswer) -> str:
    """The text that stands for this answer when a later prompt shows it."""
    final_text = (answer.final_text or "").strip()
    if not answer.code_block:
        return final_text or (answer.reasoning_text or "").strip()
    if RATIONALE_SECTION_RE.search(final_text) and FINAL_MODEL_HEADING_RE.search(final_text):
        return final_text
    if answer.reasoning_source in VISIBLE_REASONING_SOURCES and answer.reasoning_text:
        rationale = answer.reasoning_text.strip()
    else:
        rationale = "No explicit visible rationale was provided."
    return "\n\n".join(["## Rationale", rationale, "## Final Model", f"```python\n{answer.code_block.strip()}\n```"])


def compose_recovered_answer(original: CandidateAnswer, repair: CandidateAnswer) -> CandidateAnswer:
    """Join a truncated answer with the model from its repair call."""
    final_text = (repair.final_text or "").strip()
    if not final_text:
        code = repair.code_block.strip() if repair.code_block else ""
        final_text = "\n\n".join(["## Final Model", f"```python\n{code}\n```"])
    return CandidateAnswer(
        parse_status="ok",
        final_text=final_text,
        reasoning_text=original.reasoning_text or repair.reasoning_text,
        reasoning_source=original.reasoning_source if original.reasoning_text else repair.reasoning_source,
        code_block=repair.code_block,
        model_id=stable_hash(repair.code_block or final_text),
        parse_error=None,
    )


def _extract_code_block(text: str) -> str | None:
    """The first block after the last model heading, else the last block of the answer."""
    headings = list(MODEL_SECTION_RE.finditer(text))
    if headings:
        match = ANY_BLOCK_RE.search(text[headings[-1].end() :].strip())
        if match:
            return match.group(1).strip()
    blocks = list(ANY_BLOCK_RE.finditer(text))
    return blocks[-1].group(1).strip() if blocks else None


def _extract_reasoning(final_text: str, provider_reasoning: str | None) -> tuple[str | None, str]:
    """Return (reasoning text, source), preferring what the answer itself shows."""
    headings = list(MODEL_SECTION_RE.finditer(final_text))
    before_model = final_text[: headings[-1].start()] if headings else final_text

    rationale_headings = list(RATIONALE_SECTION_RE.finditer(before_model))
    if rationale_headings:
        start = rationale_headings[-1].end()
        code = ANY_BLOCK_RE.search(before_model, start)
        rationale = before_model[start : code.start() if code else len(before_model)].strip()
        if rationale:
            return rationale, "visible_rationale"
    if headings:
        prefix = _strip_reasoning_heading(before_model)
        if prefix:
            return prefix, "visible_trace"
    if provider_reasoning:
        return provider_reasoning, "provider_reasoning"
    python_block = PYTHON_BLOCK_RE.search(final_text)
    prefix = _strip_reasoning_heading(final_text[: python_block.start()] if python_block else final_text)
    if prefix:
        return prefix, "content_prefix"
    return None, "none"


def _strip_reasoning_heading(text: str) -> str:
    return REASONING_HEADING_RE.sub("", text.strip()).strip()
