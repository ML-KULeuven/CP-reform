"""Search strategies: which earlier attempts the next prompt shows.

A strategy maps the history and the iteration to the retained attempts and,
for EoH, a variation operator (line 3 of Algorithm 1 in the paper). Retained
attempts are always returned in chronological order.
"""

import math
import random

from .config import ContextConfig, RetentionStrategy, canonicalize_retention_settings
from .prompting import render_eoh_context, render_retained_answers
from .types import HistoryItem, ManagedContext

# EoH (Liu et al., ICML 2024) cycles through two exploration operators that
# take two parents and two modification operators that take one. The population
# is first formed after 2 * population_size attempts, as in LLM4AD.
EOH_OPERATOR_CYCLE = ("e1", "e2", "m1", "m2")
EOH_INITIAL_MULTIPLIER = 2
PDR_WARMSTART_INITIAL_MULTIPLIER = 2
PDR_QUALITY_WEIGHT = 0.5  # lambda in the PDR selection rule


def select_context(history: list[HistoryItem], context_cfg: ContextConfig, iteration: int = 1) -> ManagedContext:
    """Apply the configured strategy to the history, for the prompt of `iteration`."""
    strategy, x, y = canonicalize_retention_settings(
        context_cfg.retention_strategy, context_cfg.retention_x, context_cfg.retention_y
    )
    operator = None
    if strategy == RetentionStrategy.SAMPLING:
        selected = []
    elif strategy == RetentionStrategy.FULL_HISTORY:
        selected = _chronological(history)
    elif strategy == RetentionStrategy.WALK:
        selected = _last(history, x)
    elif strategy == RetentionStrategy.ELITIST:
        selected = _chronological(_fastest_valid(history, x))
    elif strategy == RetentionStrategy.WALK_ELITIST:
        keep = {item.card_id for item in [*_last(history, x), *_fastest_valid(history, y)]}
        selected = [item for item in _chronological(history) if item.card_id in keep]
    elif strategy == RetentionStrategy.PDR:
        selected = _pdr(history, x)
    elif strategy == RetentionStrategy.PDR_WARMSTART:
        selected = _pdr_warmstart(history, x)
    elif strategy in (RetentionStrategy.EOH, RetentionStrategy.EOH_FEEDBACK):
        selected, operator = _eoh_parents(history, x, iteration)
    else:
        raise ValueError(f"Unsupported retention strategy: {strategy}")

    if strategy in (RetentionStrategy.EOH, RetentionStrategy.EOH_FEEDBACK):
        rendered_text = render_eoh_context(
            selected, [], include_parent_feedback=strategy == RetentionStrategy.EOH_FEEDBACK
        )
    else:
        rendered_text = render_retained_answers(selected)
    card_ids = [item.card_id for item in selected]
    return ManagedContext(
        retention_strategy=strategy,
        rendered_text=rendered_text,
        card_ids=card_ids,
        selected_items=list(selected),
        prompt_card_ids=list(card_ids),
        dropped_card_ids=[],
        task_operator=operator,
    )


def best_valid_item(history: list[HistoryItem]) -> HistoryItem | None:
    fastest = _fastest_valid(history, 1)
    return fastest[0] if fastest else None


def _chronological(items: list[HistoryItem]) -> list[HistoryItem]:
    return sorted(items, key=lambda item: (item.iteration, item.model_id))


def _last(history: list[HistoryItem], count: int) -> list[HistoryItem]:
    return _chronological(history)[-count:] if count > 0 else []


def _total_time(item: HistoryItem) -> float:
    evaluation = item.evaluation_summary
    if evaluation is None or evaluation.total_time_s is None:
        return float("inf")
    return float(evaluation.total_time_s)


def _fastest_valid(history: list[HistoryItem], count: int, distinct: bool = False) -> list[HistoryItem]:
    """The `count` valid attempts with the lowest total training runtime.

    With `distinct`, a model submitted again keeps only its first attempt.
    """
    if count <= 0:
        return []
    valid = []
    seen: set[str] = set()
    for item in _chronological(history):
        if not item.is_valid_candidate or (distinct and item.model_id in seen):
            continue
        seen.add(item.model_id)
        valid.append(item)
    valid.sort(key=lambda item: (_total_time(item), item.iteration, item.model_id))
    return valid[:count]


def _pdr(history: list[HistoryItem], count: int) -> list[HistoryItem]:
    """Profile-Diverse Retention (PDR).

    Keep the fastest valid attempt, then repeatedly add the attempt with the
    highest lambda * quality + (1 - lambda) * distance to the nearest retained
    attempt. Only valid attempts take part: the others have no comparable
    per-instance runtimes.
    """
    candidates = _fastest_valid(history, len(history), distinct=True)
    if count <= 0 or not candidates:
        return []
    quality = _pdr_quality(candidates)
    profiles = _pdr_profiles(candidates)
    selected = [candidates[0]]
    remaining = candidates[1:]

    def score(item: HistoryItem) -> float:
        novelty = min(_pdr_distance(profiles[item.card_id], profiles[other.card_id]) for other in selected)
        return PDR_QUALITY_WEIGHT * quality[item.card_id] + (1.0 - PDR_QUALITY_WEIGHT) * novelty

    while remaining and len(selected) < count:
        best = min(remaining, key=lambda item: (-score(item), _total_time(item), item.iteration, item.model_id))
        selected.append(best)
        remaining.remove(best)
    return _chronological(selected)


def _pdr_warmstart(history: list[HistoryItem], count: int) -> list[HistoryItem]:
    """PDR after a warm start of 2 * count attempts generated without context."""
    count = max(1, count)
    if len(history) < PDR_WARMSTART_INITIAL_MULTIPLIER * count:
        return []
    return _pdr(history, count)


def _pdr_quality(candidates: list[HistoryItem]) -> dict[str, float]:
    """PDR quality q: min-max normalised log total runtime, 1 for the fastest."""
    logs = {item.card_id: math.log(max(_total_time(item), 1e-9)) for item in candidates}
    low, high = min(logs.values()), max(logs.values())
    if high <= low:
        return {card_id: 1.0 for card_id in logs}
    return {card_id: 1.0 - (value - low) / (high - low) for card_id, value in logs.items()}


def _pdr_profiles(candidates: list[HistoryItem]) -> dict[str, dict[str, float]]:
    """PDR profile p: per instance, the min-max normalised log runtime over the candidates."""
    profiles: dict[str, dict[str, float]] = {item.card_id: {} for item in candidates}
    by_instance: dict[str, list[tuple[str, float]]] = {}
    for item in candidates:
        for result in item.evaluation_summary.per_instance:
            if result.mean_time_s is not None and result.validity_label == "valid":
                log_time = math.log(max(float(result.mean_time_s), 1e-9))
                by_instance.setdefault(result.instance_id, []).append((item.card_id, log_time))
    for instance_id, values in by_instance.items():
        low = min(value for _, value in values)
        high = max(value for _, value in values)
        for card_id, value in values:
            profiles[card_id][instance_id] = 0.0 if high <= low else (value - low) / (high - low)
    return profiles


def _pdr_distance(left: dict[str, float], right: dict[str, float]) -> float:
    """PDR distance d: root mean square difference of two profiles."""
    shared = set(left) & set(right)
    if not shared:
        return 0.0
    return math.sqrt(sum((left[instance_id] - right[instance_id]) ** 2 for instance_id in shared) / len(shared))


def _eoh_parents(history: list[HistoryItem], pop_size: int, iteration: int) -> tuple[list[HistoryItem], str | None]:
    """Parents and operator of the next EoH prompt.

    The first 2 * pop_size attempts use no parents. After that the operators
    cycle, and parents are drawn from the population without replacement, with
    probability proportional to 1 / total training runtime. The draw is seeded
    by the iteration. A rejected attempt is shown only when the population has
    too few valid models for the operator.
    """
    pop_size = max(1, pop_size)
    initial_size = EOH_INITIAL_MULTIPLIER * pop_size
    if len(history) < initial_size:
        return [], None
    population = _eoh_population(history, pop_size)
    if not population:
        return [], None
    operator = EOH_OPERATOR_CYCLE[(len(history) - initial_size) % len(EOH_OPERATOR_CYCLE)]
    parent_count = 1 if operator in ("m1", "m2") else min(2, pop_size)

    rng = random.Random(f"eoh:{iteration}")
    remaining = [item for item in population if item.is_valid_candidate]
    parents: list[HistoryItem] = []
    while remaining and len(parents) < parent_count:
        weights = [1.0 / max(_total_time(item), 1e-9) for item in remaining]
        index = rng.choices(range(len(remaining)), weights=weights, k=1)[0]
        parents.append(remaining.pop(index))
    parents = _chronological(parents)
    parents += _last_rejected(population, parent_count - len(parents), exclude=parents)
    return _chronological(parents), operator


def _eoh_population(history: list[HistoryItem], pop_size: int) -> list[HistoryItem]:
    """The EoH population after all complete batches of the history.

    The first population comes from the first 2 * pop_size attempts. Each later
    batch of pop_size attempts is merged with the population, and the pop_size
    fastest valid models survive.
    """
    ordered = _chronological(history)
    initial_size = EOH_INITIAL_MULTIPLIER * pop_size
    population = _eoh_survivors(ordered[:initial_size], pop_size)
    for start in range(initial_size, len(ordered) - pop_size + 1, pop_size):
        population = _eoh_survivors([*population, *ordered[start : start + pop_size]], pop_size)
    return population


def _eoh_survivors(items: list[HistoryItem], pop_size: int) -> list[HistoryItem]:
    """The fastest distinct valid models; rejected attempts fill the empty slots."""
    valid = _fastest_valid(items, pop_size, distinct=True)
    if len(valid) >= pop_size:
        return valid
    rejected = _last_rejected(items, pop_size - len(valid), exclude=valid)
    return _chronological([*valid, *rejected])


def _last_rejected(items: list[HistoryItem], count: int, exclude: list[HistoryItem]) -> list[HistoryItem]:
    """The `count` most recent attempts that are not valid, in chronological order."""
    if count <= 0:
        return []
    excluded = {item.card_id for item in exclude}
    rejected = [
        item for item in _chronological(items) if not item.is_valid_candidate and item.card_id not in excluded
    ]
    return rejected[-count:]
