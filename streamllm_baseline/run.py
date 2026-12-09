"""Run the StreamLLM search on one problem.

    python -m streamllm_baseline.run --config <config.json>

The baseline is first solved on the training, validation and test instances;
an instance it does not solve within the per-instance timeout is dropped. The
search then makes `call_count` LLM calls (20 by default). Each answer holds
five streamliners. Each streamliner is added to the baseline and solved on the
training instances, where the time limit of an instance is 110% of its baseline
runtime. The next call shows the LLM the result of every streamliner. After two
calls with such feedback the conversation starts again from the instructions.

A streamliner that solves at least one training instance is retained. After
every call the three retained streamliners that save the most training time
together form the portfolio. After the last call the members of the portfolio
are solved on the test instances, one by one and in a parallel race with the
baseline. The summary also reports the earlier portfolio that scores best on
the validation instances, under keys that end in `_secondary`.

The run folder holds:

    config.json                      the configuration
    baseline.json                    baseline runtimes and the dropped instances
    prompts/call_NNN_messages.json   the messages of an LLM call
    llm/call_NNN_exchange.json       the answer, its token counts and its cost
    streamliners/<id>.txt            a proposed streamliner
    candidates/<id>.py               the baseline with that streamliner
    evaluations/<id>_train.json      its results on the training instances
    selection/call_NNN.json          the portfolio after an LLM call
    portfolio_candidates/            the models of the race
    summary.json                     the portfolio with its validation and test results

A streamliner id is `call_NNN_streamliner_K`. `candidates/` also holds every
solved model under a hash of its code.
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

from reformulation.config import ExperimentConfig, LLMConfig, load_experiment_config
from reformulation.cost import compute_llm_exchange_cost_usd
from reformulation.problem import load_instance_pool, load_problem_assets
from reformulation.providers import LLMProvider, create_provider
from reformulation.selection import InstanceSelector
from reformulation.types import InstanceRecord, LLMExchange, SelectionPlan
from reformulation.utils import REPO_ROOT, write_json, write_text

from .evaluation import Evaluator, feedback_category, retained_times
from .injection import StreamlinerSyntaxError, inject_streamliner
from .parsing import StreamlinerParseError, parse_streamliners
from .portfolio import portfolio_score, replace_portfolio_member, select_portfolio
from .prompting import assistant_json, feedback_text, fresh_messages

CANDIDATES_PER_CALL = 5
PORTFOLIO_SIZE = 3
FEEDBACK_CALLS = 2  # calls that continue a conversation before it starts again
TRAINING_CAP_FACTOR = 1.1  # time limit of a training instance, relative to its baseline runtime

EXCHANGE_FIELDS = (
    "provider", "model", "resolved_model", "content", "reasoning", "finish_reason", "prompt_tokens",
    "completion_tokens", "reasoning_tokens", "total_tokens", "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens", "requested_params", "effective_params", "latency_s",
)


@dataclass
class SearchState:
    """What the search carries from one LLM call to the next."""

    code_by_id: dict[str, str] = field(default_factory=dict)  # streamliner id -> baseline with the streamliner
    retained: dict[str, dict[str, float]] = field(default_factory=dict)  # streamliner id -> training times
    retained_id: dict[str, str] = field(default_factory=dict)  # streamliner text -> its id in `retained`
    incumbents: list[tuple[str, ...]] = field(default_factory=list)  # portfolios, each better than the last
    llm_cost_usd: float = 0.0

    def retain(self, identifier: str, streamliner: str, times: dict[str, float]) -> str | None:
        """Retain a streamliner with its training times.

        StreamLLM stores the retained streamliners by their text. A streamliner
        that is proposed again therefore replaces its earlier evaluation, and
        the incumbent portfolios refer to the new id from then on. Returns the
        id of the replaced evaluation, if there is one.
        """
        replaced = self.retained_id.get(streamliner)
        if replaced:
            del self.retained[replaced]
            self.incumbents = [
                replace_portfolio_member(portfolio, replaced, identifier) for portfolio in self.incumbents
            ]
        self.retained_id[streamliner] = identifier
        self.retained[identifier] = times
        return replaced


def run(config_path: Path, provider_override: LLMProvider | None = None) -> dict[str, Any]:
    """Run one search and return its summary (the content of `summary.json`).

    `provider_override` replaces the LLM named in the configuration; the tests pass a scripted one.
    """
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    config = load_experiment_config(config_path)
    _load_provider_environment(config)
    call_count = _call_count(payload.get("streamllm") or {})
    assets = load_problem_assets(
        config.problem.problem_dir, config.problem.solver_name, config.selection.instance_pool_path
    )
    plan = InstanceSelector().select_plan(load_instance_pool(assets.instance_pool_path), config.selection)
    run_name = f"{assets.problem_dir.name}_run_{int(config.problem.llm_run_index or 1):02d}"
    run_dir = (REPO_ROOT / config.logging.root_dir / config.problem.experiment_name / run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", payload)
    evaluator = Evaluator.from_config(config, assets.baseline_model_code, run_dir)
    instances, baseline = measure_baseline(evaluator, plan)
    provider = provider_override or create_provider(config.llm)

    search_started = time.perf_counter()
    state = SearchState()
    messages: list[dict[str, str]] = []
    for call_index in range(1, call_count + 1):
        if (call_index - 1) % (FEEDBACK_CALLS + 1) == 0:
            messages = fresh_messages(assets.baseline_model_code)
        messages = run_call(
            call_index, messages, state, provider, config.llm, evaluator, instances["train"], baseline["train"]
        )
    search_wall_time_s = time.perf_counter() - search_started

    post_selection_started = time.perf_counter()
    selection, train_best_race, validation_best_race = evaluate_portfolios(state, evaluator, instances, baseline)
    proposed = call_count * CANDIDATES_PER_CALL
    summary = {
        "status": "complete",
        "call_count": call_count,
        "candidate_count": proposed,
        "proposed_candidate_count": proposed,
        "injection_accepted_candidate_count": len(state.code_by_id),
        "injection_rejected_candidate_count": proposed - len(state.code_by_id),
        "solver_evaluated_candidate_count": len(state.code_by_id),
        "retained_candidate_count": len(state.retained),
        **selection,
        "baseline_times_s": baseline,
        "llm_cost_usd": state.llm_cost_usd,
        "search_generation_wall_time_s": search_wall_time_s,
        "post_selection_evaluation_wall_time_s": time.perf_counter() - post_selection_started,
        "total_run_wall_time_s": time.perf_counter() - search_started,
        **_race_summary(train_best_race, validation_best_race),
    }
    write_json(run_dir / "summary.json", summary)
    return summary


def measure_baseline(
    evaluator: Evaluator, plan: SelectionPlan
) -> tuple[dict[str, list[InstanceRecord]], dict[str, dict[str, float]]]:
    """Solve the instances of the three splits with the baseline and write `baseline.json`.

    Returns, per split, the instances the baseline solved and their runtimes.
    The run uses only those instances.
    """
    splits = {"train": plan.train_instances, "validation": plan.val_instances, "test": plan.test_instances}
    selected = plan.train_instances + plan.val_instances + plan.test_instances
    outcomes = evaluator.evaluate(evaluator.baseline_code, selected)
    times = {item.instance_id: item.time_s for item in outcomes if item.correct}
    dropped = [item.instance_id for item in selected if item.instance_id not in times]
    write_json(evaluator.run_dir / "baseline.json", {"times_s": times, "dropped": dropped})
    instances = {split: [item for item in items if item.instance_id in times] for split, items in splits.items()}
    baseline = {
        split: {item.instance_id: times[item.instance_id] for item in items} for split, items in instances.items()
    }
    return instances, baseline


def run_call(
    call_index: int,
    messages: list[dict[str, str]],
    state: SearchState,
    provider: LLMProvider,
    llm_config: LLMConfig,
    evaluator: Evaluator,
    train: Sequence[InstanceRecord],
    train_baseline: dict[str, float],
) -> list[dict[str, str]]:
    """One LLM call: ask for five streamliners, evaluate them and update the portfolio.

    Returns the conversation with the answer and the feedback on it added.
    """
    run_dir = evaluator.run_dir
    call = f"call_{call_index:03d}"
    write_json(run_dir / "prompts" / f"{call}_messages.json", messages)
    exchange = provider.generate(messages, llm_config)
    cost = compute_llm_exchange_cost_usd(exchange, llm_config)
    state.llm_cost_usd += cost
    write_json(run_dir / "llm" / f"{call}_exchange.json", _exchange_record(exchange, cost))

    try:
        streamliners = parse_streamliners(exchange.content, CANDIDATES_PER_CALL)
        parse_error = None
    except StreamlinerParseError as exc:
        streamliners = [""] * CANDIDATES_PER_CALL
        parse_error = str(exc)
    categories = []
    for position, streamliner in enumerate(streamliners, 1):
        identifier = f"{call}_streamliner_{position}"
        if parse_error is None:
            record = evaluate_streamliner(identifier, streamliner, state, evaluator, train, train_baseline)
        else:
            record = _rejected(f"error: {parse_error}", "response_rejected")
        write_json(run_dir / "evaluations" / f"{identifier}_train.json", record)
        categories.append(record["category"])

    portfolio = select_portfolio(state.retained, train_baseline, PORTFOLIO_SIZE)
    if portfolio:
        score = portfolio_score(portfolio, state.retained, train_baseline)
        if not state.incumbents or score > portfolio_score(state.incumbents[-1], state.retained, train_baseline):
            state.incumbents.append(portfolio)
    write_json(
        run_dir / "selection" / f"{call}.json", {"portfolio": portfolio, "strict_incumbents": state.incumbents}
    )
    return messages + [
        {"role": "assistant", "content": assistant_json(streamliners)},
        {"role": "user", "content": feedback_text(categories)},
    ]


def evaluate_streamliner(
    identifier: str,
    streamliner: str,
    state: SearchState,
    evaluator: Evaluator,
    train: Sequence[InstanceRecord],
    train_baseline: dict[str, float],
) -> dict[str, Any]:
    """Add a streamliner to the baseline, solve the training instances and retain it if it solves one.

    Returns the record of `evaluations/<id>_train.json`. Its `category` is the feedback for the LLM.
    """
    run_dir = evaluator.run_dir
    write_text(run_dir / "streamliners" / f"{identifier}.txt", streamliner)
    try:
        code = inject_streamliner(evaluator.baseline_code, streamliner)
    except StreamlinerSyntaxError as exc:
        return _rejected(f"error: {exc}", "injection_rejected")
    state.code_by_id[identifier] = code
    write_text(run_dir / "candidates" / f"{identifier}.py", code)

    caps = {instance_id: time_s * TRAINING_CAP_FACTOR for instance_id, time_s in train_baseline.items()}
    outcomes = evaluator.evaluate(code, train, caps)
    times = retained_times(outcomes, train_baseline)
    replaced = None if times is None else state.retain(identifier, streamliner, times)
    return {
        "category": feedback_category(outcomes),
        "parse_status": "accepted",
        "outcomes": [asdict(item) for item in outcomes],
        "retained": times is not None,
        "replaces_retained_candidate": replaced,
    }


def evaluate_portfolios(
    state: SearchState,
    evaluator: Evaluator,
    instances: dict[str, list[InstanceRecord]],
    baseline: dict[str, dict[str, float]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Solve the portfolios of a finished search on the validation and test instances.

    Two portfolios are tested. The portfolio of StreamLLM is the best one on
    the training instances. The second is the incumbent portfolio with the
    highest score on the validation instances. Returns their part of the
    summary and the test race of each.
    """
    train_best = select_portfolio(state.retained, baseline["train"], PORTFOLIO_SIZE)
    members = sorted({member for portfolio in [*state.incumbents, train_best] for member in portfolio})
    val_eval = solve_members(members, instances["validation"], baseline["validation"], state.code_by_id, evaluator)
    val_times = {identifier: entry["times"] for identifier, entry in val_eval.items()}
    validation_best = max(
        state.incumbents,
        key=lambda portfolio: portfolio_score(portfolio, val_times, baseline["validation"]),
        default=(),
    )

    test = instances["test"]
    members = sorted(set(validation_best) | set(train_best))
    test_eval = solve_members(members, test, baseline["test"], state.code_by_id, evaluator)
    test_times = {identifier: entry["times"] for identifier, entry in test_eval.items()}
    train_best_race = evaluator.race(state.code_by_id, train_best, test) if test and train_best else []
    if validation_best == train_best:
        validation_best_race = train_best_race
    elif test and validation_best:
        validation_best_race = evaluator.race(state.code_by_id, validation_best, test)
    else:
        validation_best_race = []

    selection = {
        "primary_selection_protocol": "official_training_best_portfolio",
        "primary_portfolio": train_best,
        "train_best_portfolio": train_best,
        "validation_best_portfolio_secondary": validation_best,
        "strict_training_incumbents": state.incumbents,
        "validation_secondary": val_eval,
        "test_individual": test_eval,
        # The time a portfolio saves when each test instance takes the time of its fastest member.
        "test_primary_virtual_best_time_saved_s": portfolio_score(train_best, test_times, baseline["test"]),
        "test_validation_selected_virtual_best_time_saved_s_secondary": portfolio_score(
            validation_best, test_times, baseline["test"]
        ),
    }
    return selection, train_best_race, validation_best_race


def solve_members(
    identifiers: Sequence[str],
    instances: Sequence[InstanceRecord],
    baseline_times: dict[str, float],
    code_by_id: dict[str, str],
    evaluator: Evaluator,
) -> dict[str, dict[str, Any]]:
    """Solve streamliners on validation or test instances, with the per-instance timeout as the time limit.

    Returns the outcomes and the time per instance of each streamliner. An
    instance it fails on counts with the baseline time.
    """
    if not instances:
        return {}
    results = {}
    for identifier in identifiers:
        outcomes = evaluator.evaluate(code_by_id[identifier], instances)
        results[identifier] = {
            "outcomes": [asdict(item) for item in outcomes],
            "times": retained_times(outcomes, baseline_times) or dict(baseline_times),
        }
    return results


def _rejected(category: str, parse_status: str) -> dict[str, Any]:
    """Record of a streamliner that could not be solved."""
    return {"category": category, "parse_status": parse_status, "outcomes": [], "retained": False}


def _race_summary(
    train_best_race: list[dict[str, Any]], validation_best_race: list[dict[str, Any]]
) -> dict[str, Any]:
    """The summary keys of the two test races."""

    def totals(records: list[dict[str, Any]]) -> tuple[float, float, float | None]:
        first_valid_s = sum(float(item["first_valid_solution_wall_time_s"] or 0.0) for item in records)
        worker_s = sum(item["worker_wall_seconds_until_stop"] for item in records)
        rescued = sum(bool(item["rescued_by_baseline"]) for item in records) / len(records) if records else None
        return first_valid_s, worker_s, rescued

    first_valid_s, worker_s, rescued = totals(train_best_race)
    validation_first_valid_s, validation_worker_s, validation_rescued = totals(validation_best_race)
    return {
        "test_portfolio_parallel": train_best_race,
        "test_portfolio_parallel_primary_train_selected": train_best_race,
        "test_portfolio_parallel_validation_selected_secondary": validation_best_race,
        "portfolio_first_valid_solution_wall_time_s": first_valid_s,
        "portfolio_worker_wall_seconds_until_stop": worker_s,
        "validation_selected_portfolio_first_valid_solution_wall_time_s_secondary": validation_first_valid_s,
        "validation_selected_portfolio_worker_wall_seconds_until_stop_secondary": validation_worker_s,
        # Share of the test instances on which the baseline was the first component with a valid answer.
        "baseline_rescue_fraction": rescued,
        "validation_selected_baseline_rescue_fraction_secondary": validation_rescued,
    }


def _exchange_record(exchange: LLMExchange, cost_usd: float) -> dict[str, Any]:
    return {name: getattr(exchange, name) for name in EXCHANGE_FIELDS} | {"cost_usd": cost_usd}


def _call_count(settings: dict[str, Any]) -> int:
    """Number of LLM calls of the `streamllm` section. Its other settings are fixed in this code."""
    call_count = int(settings.get("call_count", 20))
    fixed = {
        "candidates_per_call": CANDIDATES_PER_CALL,
        "portfolio_size": PORTFOLIO_SIZE,
        "feedback_calls_per_cycle": FEEDBACK_CALLS,
    }
    for key, value in fixed.items():
        if int(settings.get(key, value)) != value:
            raise ValueError(f"streamllm.{key} must be {value}")
    return call_count


def _load_provider_environment(config: ExperimentConfig) -> None:
    """Load `.env` from the repository root. A variable that is set in the shell keeps its value."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    key_env = str(config.llm.api_key_env or "").strip()
    if key_env and not os.getenv(key_env, "").strip():
        raise RuntimeError(
            f"Missing {key_env}. The runner loads {REPO_ROOT / '.env'} automatically; "
            f"check that the variable exists there or export it in this shell."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.config), indent=2))


if __name__ == "__main__":
    main()
