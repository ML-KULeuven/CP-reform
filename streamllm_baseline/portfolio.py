"""The portfolio objective of StreamLLM.

A portfolio is a set of streamliners. On an instance it takes the time of its
fastest member, and its score is the time this saves over the baseline, summed
over the instances. An instance where no member beats the baseline adds nothing.

`candidate_times` maps a streamliner to its time per instance. A missing
instance counts as the baseline time.
"""

import itertools
from typing import Mapping, Sequence


def select_portfolio(
    candidate_times: Mapping[str, Mapping[str, float]],
    baseline_times: Mapping[str, float],
    size: int = 3,
) -> tuple[str, ...]:
    """Return the `size` streamliners with the highest score; the first such set wins a tie."""
    identifiers = list(candidate_times)
    if not identifiers:
        return ()
    best: tuple[str, ...] = ()
    best_score = -1.0
    for combination in itertools.combinations(identifiers, min(size, len(identifiers))):
        score = 0.0
        for instance_id, baseline_time in baseline_times.items():
            best_time = min(candidate_times[item].get(instance_id, baseline_time) for item in combination)
            score += max(0.0, baseline_time - best_time)
        if score > best_score:
            best_score = score
            best = combination
    return best


def portfolio_score(
    portfolio: Sequence[str],
    candidate_times: Mapping[str, Mapping[str, float]],
    baseline_times: Mapping[str, float],
) -> float:
    """Time the portfolio saves over the baseline on the given instances."""
    if not portfolio:
        return 0.0
    return sum(
        max(0.0, baseline - min(candidate_times[item].get(instance_id, baseline) for item in portfolio))
        for instance_id, baseline in baseline_times.items()
    )


def replace_portfolio_member(portfolio: Sequence[str], old_identifier: str, new_identifier: str) -> tuple[str, ...]:
    """Return the portfolio with one member renamed."""
    return tuple(new_identifier if item == old_identifier else item for item in portfolio)
