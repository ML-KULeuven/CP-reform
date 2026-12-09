"""Build the prompt of one iteration (line 4 of Algorithm 1 in the paper).

The system message holds the task rules, the CPMpy documentation and the
baseline model. The first user message holds the baseline training runtimes.
Each retained attempt follows as an assistant message (rationale and model)
and a user message (feedback from its training evaluation); EoH shows its
parents in one user message. The last user message states the task.
"""

from typing import Iterable

from .config import ExperimentConfig, RetentionStrategy
from .solvers import solver_display_name
from .token_budget import estimate_message_tokens
from .types import CandidateAnswer, EvaluationSummary, HistoryItem, InstanceRecord, ManagedContext, ProblemAssets


SYSTEM_INSTRUCTIONS = """## Role
You are an expert in constraint programming.
Your objective is to reformulate a given CPMpy baseline model to maximize solving efficiency, while strictly preserving semantic correctness.
A successful reformulation must be: (1) semantically equivalent to the baseline, and (2) faster for the target solver than the baseline or any previously discovered valid candidate.

## Output Format
Your visible answer must contain exactly two top-level sections, in this order:
```
## Rationale
Provide a technical analysis of the reformulation strategy. Explain why semantic equivalence is maintained and provide a theoretical justification for the expected performance improvement.
## Final Model
One fenced `python` code block with the complete model.
```

## Rules
1. Keep the function signature build_model(data) -> (model, extractor) and the same input contract (data keys and meaning) as the baseline.
2. You may change decision variables or viewpoints freely, but extractor() must return the exact same JSON structure as the baseline (same keys and value types); how you map your variables to it is up to you.
3. Preserve semantics exactly: the model must not accept invalid solutions and must stay satisfiable for any instance possible (even out of this training set).
4. Dependencies: `import cpmpy as cp`, numpy, and the Python standard library only. Prefer `cp.sum`, `cp.max`, `cp.min`, `cp.any`, `cp.all` over Python built-ins.
5. Integer modeling only (floats/fractional constants are strictly not allowed); no printing, no file I/O, no extra scripts, no solving.
6. Treat prior proposals as explored candidates; do not repeat a previous model with only superficial changes.

## CPMpy Documentation

CPMpy is a Constraint Programming and Modeling library in Python, based on numpy.

### Model
- `cp.Model(*constraints)`: create a model.
- `model += constraint`: add a constraint.
- `model.minimize(expr)` / `model.maximize(expr)`: set optimization objective.

### Variables
- `cp.boolvar(shape=None)`: Boolean decision variable(s).
- `cp.intvar(lb, ub, shape=None)`: Integer decision variable(s).
- `cp.cpm_array(arr)`: CPMpy-aware array helper.
- Values: `x.value()`, arrays via `x.value().tolist()`.

### Core expressions / operators
- Comparisons: `==`, `!=`, `<`, `<=`, `>`, `>=`.
- Arithmetic: `+`, `-`, `*`, `//`, `%`, `**`, unary `-`.
- CAUTION (broadcasting): unlike NumPy, `*` between arrays of different rank does not broadcast reliably (e.g. a rank-2 array times a rank-1 vector silently mis-aligns elements). For such products use `np.multiply(a, b)` or explicit indexing.
- Logic: `&`, `|`, `~`, `^`, implication `a.implies(b)`.
- Aggregations: `cp.sum`, `cp.abs`, `cp.max`, `cp.min`, `cp.all`, `cp.any`.
- Indexing with decision vars: use `x[idx]`; for Python lists, wrap with `cp.cpm_array(...)` first.

### Global constraints
- `cp.AllDifferent(*args)`: All arguments have different values.
- `cp.AllDifferentExcept0(*args)`: All nonzero arguments have different values.
- `cp.AllDifferentExceptN(args, n)`: All arguments except those equal to a value in 'n' have a distinct value.
- `cp.AllEqual(*args)`: All arguments have the same value.
- `cp.AllEqualExceptN(args, n)`: All arguments except those equal to a value in 'n' have the same value.
- `cp.Circuit(*args)`: Variables form a circuit (e.g., for routing), where x[i] = j means that j is the successor of i.
- `cp.Inverse(array1, array2)`: Inverse (aka channeling / assignment) constraint. The value of array1[i] is the index of the value in array2.
- `cp.Table(array, table)`: Variables in array must match a row in table.
- `cp.ShortTable(array, table)`: Extension of the `Table` constraint where the `table` matrix may contain wildcards, meaning there are no restrictions for the corresponding variable in that tuple.
- `cp.NegativeTable(array, table)`: The values of the variables in 'array' do not correspond to any row in 'table'.
- `cp.IfThenElse(cond, if_true, if_false)`: If cond is true, then if_true else if_false. All arguments must be boolean expressions.
- `cp.InDomain(expr, domain)`: Defines non-interval domains for an expression.
- `cp.Xor(arg_list)`: Exclusive-or constraint for the arguments.
- `cp.Cumulative(start, duration, end, demand, capacity)`: Ensures no task overlaps and respects resource capacity.
- `cp.Precedence(vars, p)`: Constraint enforcing some values have precedence over others. If vars[i] = p[j+1], then there exists a vars[i'] = p[j] with i' < i
- `cp.NoOverlap(start, dur, end)`: Ensures that the intervals defined by start, dur, and end do not overlap.
- `cp.GlobalCardinalityCount(vars, vals, occ)`: Specifies the number of occurrences of values in a variable list.
- `cp.Increasing(array)`: The elements of array are in non-decreasing order.
- `cp.IncreasingStrict(array)`: Same as Increasing, but strictly increasing.
- `cp.Decreasing(array)`: The elements of array are in non-increasing order.
- `cp.DecreasingStrict(array)`: Same as Decreasing, but strictly decreasing.
- `cp.LexLess(l1, l2)`: List l1 is lexicographically less than list l2.
- `cp.LexLessEq(l1, l2)`: List l1 is lexicographically less than or equal to list l2.
- `cp.LexChainLess(X)`: All rows of matrix X are lexicographically ordered.
- `cp.LexChainLessEq(X)`: Same as LexChainLess, but with less than or equal.
- `cp.DirectConstraint(name, arguments, novar=None)`: Directly call a solver-specific global constraint by name. Arguments should be a tuple of arguments to pass to the solver function with name 'name'. novar is a list of indices (offset 0) of arguments in `arguments` that contain no variables, that can be passed 'as is' without scanning for variables.

### Global functions
- `cp.Minimum(arg_list)`: Computes the minimum value of the arguments.
- `cp.Maximum(arg_list)`: Computes the maximum value of the arguments.
- `cp.Abs(expr)`: Computes the absolute value of an expression.
- `cp.Element(arr, idx)`: Enforces arr[idx] to match a specific result. It is generally better to use `arr[idx]` directly.
- `cp.Count(arr, val)`: Counts occurrences of val in arr.
- `cp.Among(arr, vals)`: Counts variables taking values in vals.
- `cp.NValue(arr)`: Counts distinct values in arr.
- `cp.NValueExcept(arr, n)`: Counts distinct values in arr excluding n.
"""

# The documentation block alone, for the StreamLLM baseline prompts.
CPMPY_DOCUMENTATION = "## CPMpy Documentation" + SYSTEM_INSTRUCTIONS.split(
    "## CPMpy Documentation", 1
)[1]


def build_messages(
    config: ExperimentConfig,
    assets: ProblemAssets,
    selected_instances: list[InstanceRecord],
    managed_context: ManagedContext,
) -> tuple[list[dict[str, str]], str]:
    baseline_runtimes = _render_baseline_runtimes(selected_instances)
    initial_user_prompt = "\n\n".join(
        [
            "## Baseline Training Runtimes",
            baseline_runtimes,
        ]
    )

    base_messages = [
        {"role": "system", "content": _render_system_instructions(config, assets, managed_context.task_operator)},
        {"role": "user", "content": initial_user_prompt},
    ]
    strategy = str(config.context.retention_strategy)
    selected_items = _conversation_items(managed_context.selected_items)
    retained_items = selected_items
    if strategy == RetentionStrategy.FULL_HISTORY:
        retained_items = _fit_retained_items_to_prompt_budget(
            config=config,
            base_messages=base_messages,
            retained_items=retained_items,
            selected_instances=selected_instances,
        )
    retained_card_ids = {item.card_id for item in retained_items}
    managed_context.prompt_card_ids = [item.card_id for item in retained_items]
    managed_context.dropped_card_ids = [
        item.card_id for item in selected_items if item.card_id not in retained_card_ids
    ]
    messages = _build_raw_history_messages(
        base_messages,
        retained_items,
        selected_instances,
        eoh_mode=strategy in EOH_STRATEGIES,
        eoh_parent_feedback=strategy == RetentionStrategy.EOH_FEEDBACK,
    )
    has_history = bool(retained_items)

    messages.append(
        {
            "role": "user",
            "content": _render_next_task(has_history=has_history, operator=managed_context.task_operator),
        }
    )
    rendered = _render_message_transcript(messages)
    return messages, rendered


def build_code_recovery_messages(
    original_messages: list[dict[str, str]],
    partial_answer: CandidateAnswer,
) -> tuple[list[dict[str, str]], str]:
    partial_context = _partial_answer_context(partial_answer)
    messages = [
        *original_messages,
        {"role": "assistant", "content": partial_context},
        {
            "role": "user",
            "content": "\n\n".join(
                [
                    "## Recovery Task",
                    (
                        "The previous answer stopped before a complete final CPMpy model could be parsed. "
                        "Use the partial answer above and the original context to produce a concise visible rationale "
                        "and the final model now. Return exactly two sections: `## Rationale` and `## Final Model`. "
                        "The `## Final Model` section must contain one complete fenced `python` code block."
                    ),
                ]
            ),
        },
    ]
    return messages, _render_message_transcript(messages)


def render_retained_answers(items: Iterable[HistoryItem]) -> str:
    rendered_items: list[str] = []
    for item in _conversation_items(items):
        sections = [
            "### Retained assistant proposal",
            item.answer_text.strip(),
            "### Feedback for retained proposal",
            _render_candidate_feedback(item, []),
        ]
        rendered_items.append("\n\n".join(section for section in sections if section))
    return "\n\n---\n\n".join(rendered_items)


def render_eoh_context(
    items: Iterable[HistoryItem],
    selected_instances: list[InstanceRecord],
    *,
    include_parent_feedback: bool = False,
) -> str:
    parents = [item for item in _conversation_items(items) if item.is_valid_candidate]
    rejected = [item for item in _conversation_items(items) if not item.is_valid_candidate]
    sections: list[str] = []
    if parents:
        sections.append("## Parent Models")
        for index, item in enumerate(parents, start=1):
            parent_sections = [
                f"### Parent {index}",
                item.answer_text.strip(),
            ]
            if include_parent_feedback:
                parent_sections.append(_render_candidate_feedback(item, selected_instances))
            sections.append("\n\n".join(parent_sections))
    if rejected:
        sections.append("## Rejected Examples")
        for index, item in enumerate(rejected, start=1):
            sections.append(
                "\n\n".join(
                    [
                        f"### Rejected Example {index}",
                        item.answer_text.strip(),
                        _render_eoh_rejected_note(item, selected_instances),
                    ]
                )
            )
    return "\n\n".join(section for section in sections if section)


def _build_raw_history_messages(
    base_messages: list[dict[str, str]],
    retained_items: list[HistoryItem],
    selected_instances: list[InstanceRecord],
    *,
    eoh_mode: bool = False,
    eoh_parent_feedback: bool = False,
) -> list[dict[str, str]]:
    messages = list(base_messages)
    if eoh_mode:
        context = render_eoh_context(
            retained_items,
            selected_instances,
            include_parent_feedback=eoh_parent_feedback,
        )
        if context:
            messages.append({"role": "user", "content": context})
        return messages
    for item in retained_items:
        messages.append({"role": "assistant", "content": item.answer_text.strip()})
        messages.append({"role": "user", "content": _render_candidate_feedback(item, selected_instances)})
    return messages


def _fit_retained_items_to_prompt_budget(
    *,
    config: ExperimentConfig,
    base_messages: list[dict[str, str]],
    retained_items: list[HistoryItem],
    selected_instances: list[InstanceRecord],
) -> list[HistoryItem]:
    """Full-history: drop the oldest attempts until the prompt fits the context window."""
    context_window = config.llm.context_window_tokens
    output_budget = config.llm.max_output_tokens
    if context_window is None or output_budget is None:
        return retained_items

    prompt_budget = int(context_window) - int(output_budget) - int(config.llm.output_token_safety_margin)
    if prompt_budget < 1:
        return []

    retained = list(retained_items)
    while retained:
        messages = _build_raw_history_messages(base_messages, retained, selected_instances)
        messages.append({"role": "user", "content": _render_next_task(has_history=True)})
        token_count, _ = estimate_message_tokens(messages, config.llm.model)
        if token_count <= prompt_budget:
            return retained
        retained = retained[1:]
    return []


def _conversation_items(items: Iterable[HistoryItem]) -> list[HistoryItem]:
    return sorted(list(items), key=lambda item: (item.iteration, item.model_id))


def _render_system_instructions(config: ExperimentConfig, assets: ProblemAssets, operator: str | None = None) -> str:
    instructions = SYSTEM_INSTRUCTIONS
    if str(config.context.retention_strategy) in EOH_STRATEGIES:
        instructions = instructions.replace(
            "faster for the target solver than the baseline or any previously discovered valid candidate.",
            "faster for the target solver. The evolutionary task for this iteration is stated below.",
        )
    capping_description = (
        "Training uses adaptive total-runtime capping: a capped result has unknown true runtime and only means it did not beat the current training incumbent."
        if config.evaluation.adaptive_capping
        else "Training uses a constant total-runtime cap derived from the baseline: a capped result has unknown true runtime and only means it did not finish within the budget."
    )
    run_context_lines = [
        f"Target solver: {solver_display_name(config.problem.solver_name)} through CPMpy, benchmarked single-threaded.",
        capping_description,
    ]
    run_context = "\n".join(run_context_lines)
    baseline_model = f"```python\n{assets.baseline_model_code.strip()}\n```"
    return "\n\n".join(
        [
            instructions,
            "## Run Context",
            run_context,
            "## Baseline Model",
            baseline_model,
        ]
    )


EOH_STRATEGIES = (RetentionStrategy.EOH, RetentionStrategy.EOH_FEEDBACK)

# Task text of the EoH operators e1, e2, m1 and m2, adapted from the EoH
# prompts in LLM4AD ("algorithm" became "equivalent model").
EOH_TASK_LEADS = {
    "e1": (
        "Create a new semantically equivalent reformulation that takes a fundamentally different modelling "
        "approach from each parent model above. Avoid superficial syntax changes. The reformulation "
        "should be expected to improve solving efficiency over the original baseline."
    ),
    "e2": (
        "Create a new semantically equivalent reformulation using common or compatible ideas from the parent "
        "models above. You may either combine compatible parent components, extend the shared ideas, or "
        "instantiate them in a substantially different way. Do not blindly concatenate parent models. The reformulation "
        "should be expected to improve solving efficiency over the original baseline."
    ),
    "m1": (
        "Create a new semantically equivalent reformulation by making a local structural change to the model "
        "given above while preserving its main reformulation idea. The reformulation should be expected to "
        "improve solving efficiency over the given parent for the target solver."
    ),
    "m2": (
        "Create a new semantically equivalent reformulation by modifying one specific solver-facing component "
        "of the model given above, while keeping the main model structure unchanged. The reformulation should "
        "be expected to improve solving efficiency over the given parent for the target solver."
    ),
}


def _render_next_task(*, has_history: bool, operator: str | None = None) -> str:
    if has_history and operator in EOH_TASK_LEADS:
        lead = EOH_TASK_LEADS[operator]
    else:
        lead = "Propose one materially new faster equivalent model."
    return "\n\n".join(
        [
            "## Task",
            lead,
        ]
    )


FEEDBACK_ERROR_DETAIL_MAX_CHARS = 300


def _render_candidate_feedback(item: HistoryItem, selected_instances: list[InstanceRecord]) -> str:
    return "\n".join(["## Measured Performance", "", *_candidate_feedback_lines(item, selected_instances)])


def _candidate_feedback_lines(item: HistoryItem, selected_instances: list[InstanceRecord]) -> list[str]:
    evaluation = item.evaluation_summary
    if (item.parse_status or "ok") != "ok" or evaluation is None:
        return _not_evaluated_feedback_lines(item)
    if not evaluation.valid:
        return _invalid_feedback_lines(item, evaluation, selected_instances)
    if evaluation.capped_by_timeout:
        return _capped_feedback_lines(evaluation, selected_instances)
    if evaluation.timeout_instances > 0:
        return _instance_timeout_feedback_lines(evaluation, selected_instances)
    return _valid_feedback_lines(evaluation, selected_instances)


def _render_eoh_rejected_note(item: HistoryItem, selected_instances: list[InstanceRecord]) -> str:
    evaluation = item.evaluation_summary
    if (item.parse_status or "ok") != "ok" or evaluation is None:
        label = item.parse_status if (item.parse_status or "ok") != "ok" else "not_evaluated"
        detail = _compact_error_detail(item.parse_error or item.error_label)
        suffix = f" Error: {detail}" if detail else ""
        return f"Rejected example note: not used as a parent because no runnable model was available ({label}).{suffix}"
    if not evaluation.valid:
        short_label = (
            evaluation.validity_label[len("invalid_") :]
            if evaluation.validity_label.startswith("invalid_")
            else evaluation.validity_label
        )
        detail = _compact_error_detail(item.error_label or evaluation.stop_reason)
        suffix = f" Error: {detail}" if detail else ""
        return f"Rejected example note: not used as a parent because it was invalid ({short_label}).{suffix}"
    if evaluation.capped_by_timeout:
        return "Rejected example note: not used as a parent because evaluation hit the iteration cap; true runtime is unknown."
    if evaluation.timeout_instances > 0:
        return "Rejected example note: not used as a parent because at least one training instance hit the per-instance timeout."
    return "Rejected example note: not used as a parent because it did not produce a completed valid training evaluation."


def _not_evaluated_feedback_lines(item: HistoryItem) -> list[str]:
    label = item.parse_status if (item.parse_status or "ok") != "ok" else "not_evaluated"
    lines = [f"Result: not evaluated - no runnable model could be parsed from the answer ({label})."]
    detail = _compact_error_detail(item.parse_error or item.error_label)
    if detail:
        lines.append(f"Error: {detail}")
    return lines


def _invalid_feedback_lines(
    item: HistoryItem,
    evaluation: EvaluationSummary,
    selected_instances: list[InstanceRecord],
) -> list[str]:
    label = evaluation.validity_label
    where = _instances_phrase(_bins_with_label(evaluation, selected_instances, label), 1)
    descriptions = {
        "invalid_unsat": f"the model reported {where} unsatisfiable, but it is satisfiable under the baseline",
        "invalid_semantic": f"a solution on {where} failed semantic verification against the baseline",
        "invalid_error": f"a runtime error occurred while building or solving {where}",
    }
    description = descriptions.get(label, f"the candidate failed on {where}")
    short_label = label[len("invalid_"):] if label.startswith("invalid_") else label
    lines = [
        f"Result: invalid ({short_label}) - {description}. "
        f"Solved {evaluation.solved_instances}/{evaluation.total_instances} instances before stopping; "
        "candidate rejected."
    ]
    detail = _compact_error_detail(item.error_label or evaluation.stop_reason)
    if detail:
        lines.append(f"Error: {detail}")
    return lines


def _capped_feedback_lines(
    evaluation: EvaluationSummary,
    selected_instances: list[InstanceRecord],
) -> list[str]:
    cap_text = ""
    if evaluation.iteration_timeout_s is not None:
        cap_text = f" ({float(evaluation.iteration_timeout_s):.2f}s)"
    lines = [
        f"Result: capped - evaluation stopped at the iteration cap{cap_text} after solving "
        f"{evaluation.solved_instances}/{evaluation.total_instances} instances; true total runtime unknown, "
        "so it did not beat the incumbent that set the cap."
    ]
    subset = _solved_subset_line(evaluation, selected_instances)
    if subset:
        lines.append(subset)
    return lines


def _instance_timeout_feedback_lines(
    evaluation: EvaluationSummary,
    selected_instances: list[InstanceRecord],
) -> list[str]:
    where = _instances_phrase(
        _bins_with_label(evaluation, selected_instances, "timeout_instance"),
        evaluation.timeout_instances,
    )
    lines = [
        f"Result: stopped early - {where} hit the per-instance timeout with "
        f"{evaluation.solved_instances}/{evaluation.total_instances} instances solved; "
        "the total runtime is not comparable to the baseline."
    ]
    subset = _solved_subset_line(evaluation, selected_instances)
    if subset:
        lines.append(subset)
    return lines


def _valid_feedback_lines(
    evaluation: EvaluationSummary,
    selected_instances: list[InstanceRecord],
) -> list[str]:
    lines = [
        f"Result: valid - solved {evaluation.solved_instances}/{evaluation.total_instances} training instances."
    ]
    total = float(evaluation.total_time_s or 0.0)
    baseline_total = sum(float(instance.baseline_time_s) for instance in selected_instances)
    if baseline_total > 0 and total > 0:
        lines.append(
            f"Total time: {total:.2f}s vs baseline {baseline_total:.2f}s (speedup {baseline_total / total:.2f}x)."
        )
    else:
        lines.append(f"Total time: {total:.2f}s.")
    outcome = _per_instance_outcome_line(evaluation, selected_instances)
    if outcome:
        lines.append(outcome)
    return lines


def _per_instance_outcome_line(
    evaluation: EvaluationSummary,
    selected_instances: list[InstanceRecord],
) -> str | None:
    if not selected_instances:
        return None
    by_instance = {result.instance_id: result for result in evaluation.per_instance}
    total = len(selected_instances)
    faster = 0
    slower_bins: list[int | None] = []
    worst_ratio: float | None = None
    worst_bin: int | None = None
    compared = 0
    for instance in selected_instances:
        result = by_instance.get(instance.instance_id)
        if result is None or result.mean_time_s is None or result.validity_label != "valid":
            continue
        if float(instance.baseline_time_s) <= 0:
            continue
        compared += 1
        ratio = float(result.mean_time_s) / float(instance.baseline_time_s)
        if ratio < 1.0:
            faster += 1
        elif ratio > 1.0:
            slower_bins.append(instance.selection_bin_index)
            if worst_ratio is None or ratio > worst_ratio:
                worst_ratio = ratio
                worst_bin = instance.selection_bin_index
    if compared == 0:
        return None
    line = f"Per-instance: faster on {faster}/{total}, slower on {len(slower_bins)}/{total}"
    details: list[str] = []
    known_bins = [str(bin_index) for bin_index in slower_bins if bin_index is not None]
    if known_bins:
        details.append(f"slower bins: {', '.join(known_bins)}")
    if worst_ratio is not None:
        suffix = f" on bin {worst_bin}" if worst_bin is not None else ""
        details.append(f"worst {worst_ratio:.2f}x{suffix}")
    if details:
        line += " (" + "; ".join(details) + ")"
    return line + "."


def _solved_subset_line(
    evaluation: EvaluationSummary,
    selected_instances: list[InstanceRecord],
) -> str | None:
    if not selected_instances:
        return None
    by_instance = {result.instance_id: result for result in evaluation.per_instance}
    candidate_total = 0.0
    baseline_total = 0.0
    count = 0
    for instance in selected_instances:
        result = by_instance.get(instance.instance_id)
        if result is None or result.mean_time_s is None or result.validity_label != "valid" or result.solved_repeats < 1:
            continue
        candidate_total += float(result.mean_time_s)
        baseline_total += float(instance.baseline_time_s)
        count += 1
    if count == 0 or baseline_total <= 0:
        return None
    ratio = candidate_total / baseline_total
    if ratio > 1.005:
        relation = f"{ratio:.2f}x slower on that subset"
    elif ratio < 0.995:
        relation = f"{1.0 / ratio:.2f}x faster on that subset"
    else:
        relation = "about equal on that subset"
    noun = "instance" if count == 1 else "instances"
    return (
        f"Solved subset: {candidate_total:.2f}s vs baseline {baseline_total:.2f}s "
        f"on the {count} solved {noun} ({relation})."
    )


def _bins_with_label(
    evaluation: EvaluationSummary,
    selected_instances: list[InstanceRecord],
    label: str,
) -> list[int]:
    bins_by_instance = {
        instance.instance_id: instance.selection_bin_index for instance in selected_instances
    }
    bins: list[int] = []
    for result in evaluation.per_instance:
        if result.validity_label == label:
            bin_index = bins_by_instance.get(result.instance_id)
            if bin_index is not None:
                bins.append(bin_index)
    return bins


def _instances_phrase(bins: list[int], fallback_count: int) -> str:
    if not bins:
        return "an instance" if fallback_count <= 1 else f"{fallback_count} instances"
    if len(bins) == 1:
        return f"the bin-{bins[0]} instance"
    return "the instances in bins " + ", ".join(str(bin_index) for bin_index in bins)


def _compact_error_detail(text: str | None) -> str | None:
    if not text:
        return None
    compact = " ".join(str(text).split())
    if len(compact) > FEEDBACK_ERROR_DETAIL_MAX_CHARS:
        compact = compact[:FEEDBACK_ERROR_DETAIL_MAX_CHARS].rstrip() + " [truncated]"
    return compact or None


def _render_message_transcript(messages: list[dict[str, str]]) -> str:
    parts = []
    for message in messages:
        role = str(message.get("role", "unknown")).capitalize()
        parts.append(f"# {role}\n{message.get('content', '')}")
    return "\n\n".join(parts)


def _render_baseline_runtimes(selected_instances: list[InstanceRecord]) -> str:
    lines = ["| Bin | Baseline Time (s) |", "|---|---:|"]
    for item in selected_instances:
        lines.append(f"| {item.selection_bin_index or '-'} | {item.baseline_time_s:.2f} |")
    return "\n".join(lines)


def _partial_answer_context(answer: CandidateAnswer) -> str:
    parts = ["## Partial Previous Answer"]
    if answer.reasoning_text:
        parts.extend(["### Extracted Reasoning", answer.reasoning_text.strip()])
    if answer.final_text and answer.final_text.strip() != (answer.reasoning_text or "").strip():
        parts.extend(["### Raw Partial Response", answer.final_text.strip()])
    if answer.parse_error:
        parts.extend(["### Parse Failure", answer.parse_error])
    return "\n\n".join(parts)
