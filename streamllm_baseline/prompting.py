"""The prompts of the StreamLLM search.

The search is that of F. Voboril, V. Peruvemba Ramaswamy and S. Szeider,
"Generating Streamlining Constraints with Large Language Models", Journal of
Artificial Intelligence Research 84, Article 16 (2025),
https://doi.org/10.1613/jair.1.18965.

The wording of `STREAMLLM_INSTRUCTIONS` is adapted from the MIT-licensed
artifact of that paper (https://doi.org/10.5281/zenodo.17465819), whose
copyright and permission notice is in `licenses/STREAMLLM-MIT.txt`. It was
changed where the original text is about MiniZinc and does not fit a
constraint that is added to a CPMpy model.
"""

import json
from typing import Sequence

from reformulation.prompting import CPMPY_DOCUMENTATION

STREAMLLM_INSTRUCTIONS = """Objective: Analyze the given CPMpy code and suggest five additional constraints to enhance the problem-solving process. These constraints can include streamlining, implied, symmetry-breaking, or dominance-breaking constraints.

Steps:

1. Analyze Content: Read the provided CPMpy code. Understand the problem being addressed, including its variables, constraints, and optimization goals.
2. Generate additional Constraints: Based on your analysis, create five unique constraints. These should offer targeted modifications or restrictions designed to reduce the search space effectively.
3. Always return your constraints as a JSON object, adhering to the structure: {"streamliner_1": "<CPMpy constraint expression>", ..., "streamliner_5": "<CPMpy constraint expression>"}. Your final output should exclusively be the JSON object containing the five constraints.
4. As a response, you will get feedback for each constraint. Some constraints might lead to errors, timeouts, or unsatisfiable instances.
5. Use the information provided in the previous step to generate five new, and hopefully better constraints.
6. Repeat steps 3 to 5 multiple times.

Compliance Rules:

1. Response Format: Your final output should exclusively be the JSON object containing the five constraints, adhering to the structure: {"streamliner_1": "<CPMpy constraint expression>", ..., "streamliner_5": "<CPMpy constraint expression>"}.
2. Code Quality: All CPMpy expressions must be syntactically correct and functional.
3. Creativity: You're encouraged to be innovative in proposing constraints, keeping in mind their purpose: to narrow down the search space efficiently without oversimplifying the problem.

CPMpy adaptation: Each value must be a single constraint expression that can be added to the existing model. For example, use an expression such as `cp.all([condition for i in range(n)])`, not Python statements such as `for i in range(n): model += ...`. Do not import modules, replace the solver, redefine variables, delete or mutate existing constraints, rewrite build_model, or return a full program."""

# The reformulation prompts show the same CPMpy documentation.
BASE_PROMPT = STREAMLLM_INSTRUCTIONS + "\n\n" + CPMPY_DOCUMENTATION


def fresh_messages(baseline_code: str) -> list[dict[str, str]]:
    """The start of a conversation: the instructions and the baseline model."""
    return [{"role": "system", "content": BASE_PROMPT}, {"role": "user", "content": baseline_code}]


def feedback_text(categories: Sequence[str]) -> str:
    """The user message that reports the result of each streamliner of the last answer."""
    lines = ["Here are the results for the evaluation of the streamliners you provided:"]
    lines.extend(f"- streamliner_{index}: {value}." for index, value in enumerate(categories, 1))
    lines.append("Based on this feedback, please give 5 new streamliners.")
    return "\n".join(lines)


def assistant_json(streamliners: Sequence[str]) -> str:
    """The streamliners of an answer in the format the instructions ask for."""
    return json.dumps({f"streamliner_{index}": value for index, value in enumerate(streamliners, 1)})
