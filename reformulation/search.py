"""The search for a faster model: Algorithm 1 of the paper.

    measure the baseline B on the training instances          baseline.measure_baseline
    for t = 1, ..., T:                                         run_iteration
        (R_t, o_t) <- strategy(history, t)                     strategies.select_context
        P_t <- Prompt(task, B, baseline runtimes, R_t, o_t)    prompting.build_messages
        (rationale, m_t) <- LLM(P_t)                           llm_call.ask_llm
        E_t <- Eval(m_t; B, training instances)                evaluation.Evaluator
        history <- history + (rationale, m_t, E_t)
        if m_t is solution-valid and faster than all earlier attempts:
            m_t becomes an incumbent
    return the incumbent, or B, with the lowest validation runtime
                                                               model_selection.select_on_validation

The run also solves the returned model on the test instances and writes
everything to a run folder (see `artifacts`).
"""

import logging
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

from .artifacts import RunArtifacts, utc_now_iso
from .baseline import BaselineReference, build_baseline_summary, measure_baseline, training_time_cap
from .config import ExperimentConfig
from .evaluation import Evaluator
from .llm_call import ask_llm
from .model_selection import evaluate_on_test, select_on_validation
from .problem import load_instance_pool, load_problem_assets
from .prompting import build_messages
from .providers import LLMProvider, create_provider
from .records import build_history_item, build_train_summary, iteration_record
from .selection import InstanceSelector
from .solvers import ensure_solver_available
from .strategies import best_valid_item, select_context
from .types import HistoryItem, Incumbent, ManagedContext, ProblemAssets

log = logging.getLogger(__name__)


@dataclass
class SearchState:
    """What the loop carries from one iteration to the next."""

    context: ManagedContext  # the attempts retained for the next prompt
    time_cap_s: float  # cap on a candidate's total training time
    # The total runtime the cap is derived from: the baseline's, or the
    # incumbent's with adaptive capping.
    cap_reference_total_s: float
    history: list[HistoryItem] = field(default_factory=list)
    incumbents: list[Incumbent] = field(default_factory=list)  # each one faster than the one before
    rows: list[dict[str, Any]] = field(default_factory=list)  # one record per iteration


def run_search(config: ExperimentConfig, provider: LLMProvider | None = None) -> dict[str, Any]:
    """Run one search and return its summary (the content of `train_summary.json`).

    `provider` replaces the LLM named in the configuration; the tests pass a mock.
    """
    config.validate()
    assets = load_problem_assets(
        config.problem.problem_dir, config.problem.solver_name, config.selection.instance_pool_path
    )
    ensure_solver_available(config.problem.solver_name)
    plan = InstanceSelector().select_plan(load_instance_pool(assets.instance_pool_path), config.selection)
    provider = provider or create_provider(config.llm)

    artifacts = RunArtifacts.create(config)
    started_at = utc_now_iso()
    artifacts.save_run_status("running", started_at, current_phase="setup")
    artifacts.save_json("config.json", config)
    artifacts.save_json(
        "problem_assets.json",
        {
            "problem_dir": str(assets.problem_dir),
            "baseline_model_path": str(assets.baseline_model_path),
            "instance_pool_path": str(assets.instance_pool_path),
        },
    )
    selection_paths = artifacts.save_selection_plan(plan)
    evaluator = Evaluator(
        baseline_code=assets.baseline_model_code,
        solver_name=config.problem.solver_name,
        work_dir=artifacts.run_dir,
        keep_tmp_candidate_modules=bool(config.logging.keep_tmp_candidate_modules),
    )
    log.info(
        "start %s, strategy %s, model %s, run folder %s",
        assets.problem_dir.name,
        config.context.retention_strategy,
        config.llm.model,
        artifacts.run_dir,
    )

    stopped_early_reason = None
    try:
        artifacts.save_run_status("running", started_at, current_phase="baseline")
        shared = (assets.baseline_model_code, evaluator, config, artifacts)
        train = measure_baseline("train", plan.train_instances, *shared)
        test = measure_baseline("test", plan.test_instances, *shared)
        val = measure_baseline("val", plan.val_instances, *shared)
        baseline_summary = build_baseline_summary(config, plan, train, test)
        artifacts.save_json("baseline_summary.json", baseline_summary)
        train_total = float(train.evaluation.total_time_s)
        log.info("baseline: %.2fs on %d training instances", train_total, len(train.instances))

        state = SearchState(
            context=select_context([], config.context, iteration=1),
            time_cap_s=training_time_cap(train_total, config.evaluation),
            cap_reference_total_s=train_total,
        )
        search_started = time.perf_counter()
        wall_clock_limit = config.problem.problem_wall_clock_timeout_s
        for iteration in range(1, config.problem.max_iterations + 1):
            if wall_clock_limit is not None and time.perf_counter() - search_started >= float(wall_clock_limit):
                stopped_early_reason = "problem_wall_clock_timeout"
                break
            artifacts.save_run_status("running", started_at, current_phase="iteration", current_iteration=iteration)
            if not run_iteration(iteration, state, train, config, assets, provider, evaluator, artifacts):
                stopped_early_reason = "consecutive_llm_call_errors"
                log.error("iteration %d: no answer from the LLM; the search stops", iteration)
                break

        incumbent = state.incumbents[-1] if state.incumbents else None
        summary = build_train_summary(
            config=config,
            problem_name=assets.problem_dir.name,
            baseline_summary=baseline_summary,
            selection_paths=selection_paths,
            test_reference=test.summary,
            rows=state.rows,
            best_item=best_valid_item(state.history),
            incumbent=incumbent,
            cap_reference_total_s=state.cap_reference_total_s,
            time_cap_s=state.time_cap_s,
            stopped_early_reason=stopped_early_reason,
            artifacts=artifacts,
        )

        artifacts.save_run_status("running", started_at, current_phase="validation_phase")
        val_summary, selected = select_on_validation(state.incumbents, val, evaluator, config, artifacts)
        val_summary_path = artifacts.save_json("val_summary.json", val_summary)
        summary["val_summary_path"] = artifacts.run_relative(val_summary_path)
        summary["val_summary"] = val_summary

        artifacts.save_run_status("running", started_at, current_phase="test_phase")
        test_summary = evaluate_on_test(selected, state.incumbents, test, evaluator, config, artifacts)
        test_summary_path = artifacts.save_json("test_summary.json", test_summary)
        summary["test_summary_path"] = artifacts.run_relative(test_summary_path)
        summary["test_summary"] = test_summary

        train_summary_path = artifacts.save_json("train_summary.json", summary)
        artifacts.save_run_status(
            "completed",
            started_at,
            ended_at=utc_now_iso(),
            stopped_early_reason=stopped_early_reason,
            train_summary_path=artifacts.run_relative(train_summary_path),
            current_phase="completed",
        )
        log.info(
            "done: %d incumbents, selected %s, LLM cost $%.4f",
            len(state.incumbents),
            val_summary["val_selected_label"],
            summary["iteration_aggregates"]["total_llm_cost_usd"],
        )
        return summary
    except Exception as exc:
        artifacts.save_run_status(
            "failed",
            started_at,
            ended_at=utc_now_iso(),
            error_type=type(exc).__name__,
            error_message=str(exc),
            traceback=traceback.format_exc(),
            stopped_early_reason=stopped_early_reason,
            current_phase="failed",
        )
        raise


def run_iteration(
    iteration: int,
    state: SearchState,
    train: BaselineReference,
    config: ExperimentConfig,
    assets: ProblemAssets,
    provider: LLMProvider,
    evaluator: Evaluator,
    artifacts: RunArtifacts,
) -> bool:
    """One iteration of the loop of Algorithm 1; updates `state`.

    Returns False when the LLM gave no answer, in which case nothing is recorded.
    """
    started = time.perf_counter()
    context = state.context
    messages, rendered_prompt = build_messages(config, assets, train.instances, context)
    prompt_paths = artifacts.save_prompt(iteration, messages, rendered_prompt)

    llm = ask_llm(provider, messages, config, artifacts, iteration)
    if llm is None:
        return False
    answer = llm.answer
    candidate_paths = artifacts.save_candidate(iteration, answer)

    time_cap_s = state.time_cap_s
    evaluation = None
    evaluation_latency_s = None
    evaluation_paths = {"summary_path": "", "instances_path": ""}
    if answer.parse_status == "ok" and answer.code_block:
        evaluation_started = time.perf_counter()
        evaluation = evaluator.evaluate(
            answer.code_block, train.instances, config.evaluation, iteration_timeout_s=time_cap_s
        )
        evaluation_latency_s = time.perf_counter() - evaluation_started
        evaluation_paths = artifacts.save_evaluation(f"evaluations/iter_{iteration:03d}", evaluation)

    item = build_history_item(iteration, answer, evaluation, candidate_paths, llm.exchange_paths["exchange_path"])
    if config.context.keep_invalid_history or item.is_valid_candidate:
        state.history.append(item)

    # A solution-valid attempt that is faster than all earlier ones is a new incumbent.
    became_incumbent = item.is_valid_candidate and (
        not state.incumbents or float(evaluation.total_time_s) < state.incumbents[-1].train_total_time_s
    )
    if became_incumbent:
        total = float(evaluation.total_time_s)
        state.incumbents.append(Incumbent(iteration, answer.model_id, answer.code_block, total))
        if config.evaluation.adaptive_capping and total < state.cap_reference_total_s:
            state.cap_reference_total_s = total
            state.time_cap_s = training_time_cap(total, config.evaluation)

    state.context = select_context(state.history, config.context, iteration=iteration + 1)
    context_paths = artifacts.save_context_snapshot(iteration, state.history, state.context)
    state.rows.append(
        iteration_record(
            iteration=iteration,
            llm=llm,
            item=item,
            evaluation=evaluation,
            evaluation_latency_s=evaluation_latency_s,
            iteration_wall_time_s=time.perf_counter() - started,
            time_cap_s=time_cap_s,
            next_time_cap_s=state.time_cap_s,
            became_incumbent=became_incumbent,
            incumbent=state.incumbents[-1] if state.incumbents else None,
            prompt_context=context,
            next_context=state.context,
            prompt_paths=prompt_paths,
            candidate_paths=candidate_paths,
            evaluation_paths=evaluation_paths,
            context_paths=context_paths,
            config=config,
            artifacts=artifacts,
        )
    )
    log.info(
        "iteration %d/%d: %s%s%s",
        iteration,
        config.problem.max_iterations,
        item.validity_label,
        f", {evaluation.total_time_s:.2f}s" if evaluation and evaluation.total_time_s is not None else "",
        ", new incumbent" if became_incumbent else "",
    )
    return True
