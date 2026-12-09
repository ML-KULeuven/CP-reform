"""Rebuild results/ (CSV files and selected models) from the raw run logs.

Usage: python analysis/extract_from_logs.py LOGS_DIR
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"

# LLM: (folder of its search runs, prefix of its StreamLLM-single folders)
LLMS = {
    "deepseek-v4-flash": ("dsv4flash_aaai27_id_100it_all10",
                          "dsv4flash_aaai27_streamllm_single_model_selection"),
    "claude-haiku-5-5": ("haiku55low_aaai27_id_100it_3strat",
                         "haiku55low_aaai27_streamllm_single_model_selection"),
    "gpt-6-luna": ("gpt6lunalow_aaai27_id_100it_3strat",
                   "gpt6lunalow_aaai27_streamllm_single_model_selection"),
}
STREAMLLM_PORTFOLIO = "dsv4flash_aaai27_streamllm_all8_3runs"
STRATEGIES = ["sampling", "walk", "elitist", "elitist_x5", "walk+elitist", "full_history",
              "pdr", "pdr_warmstart", "eoh", "eoh_feedback"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(rows, name):
    pd.DataFrame(rows).to_csv(RESULTS / name, index=False, lineterminator="\n")


def test_speedup(entry, baseline_total):
    """Status and speedup of one model on the test set."""
    if entry is None or entry["is_baseline_selection"]:
        return "baseline", 1.0
    status = entry["validity_label"]
    if status in ("valid", "timeout_instance"):
        # A timed-out instance already counts twice its time limit in total_time_s.
        return status, baseline_total / entry["total_time_s"]
    return status, 0.5


def search_run(run_dir):
    """Metrics of one search run, its training incumbents and the path of the returned model."""
    status = read(run_dir / "run_status.json")
    train = read(run_dir / "train_summary.json")
    test = read(run_dir / "test_summary.json")
    references = train["baseline_summary"]
    totals = train["iteration_aggregates"]
    iterations = train["iterations"]
    tested = test["iterations"]
    baseline_test = test["baseline_test_summary"]["total_time_s"]

    selected = next(e for e in tested if e.get("selected_by_val"))
    test_status, speedup = test_speedup(selected, baseline_test)
    returned_baseline = test_status == "baseline"
    # The last training incumbent is tested separately when validation picked another model.
    # A run without any incumbent keeps the baseline under both selections.
    last_incumbent = selected if test["selection_coincided"] else next(
        (e for e in tested if e.get("selected_by_train") and not e.get("selected_by_val")), None)
    started, ended = (datetime.fromisoformat(status[k]) for k in ("started_at", "ended_at"))

    row = {
        "selected_iteration": 0 if returned_baseline else selected["iteration"],
        "returned_baseline": returned_baseline,
        "test_status": test_status,
        "train_instances": references["train_reference"]["total_instances"],
        "val_instances": read(run_dir / "baseline_val_reference_summary.json")["total_instances"],
        "test_instances": references["test_reference"]["total_instances"],
        "baseline_train_s": references["train_reference"]["total_time_s"],
        "baseline_test_s": baseline_test,
        "selected_test_s": baseline_test if returned_baseline else selected["total_time_s"],
        "speedup": speedup,
        "speedup_train_selected": test_speedup(last_incumbent, baseline_test)[1],
        "valid_proposals": sum(i["validity_label"] == "valid" and i["completed"] is True
                               and i["total_time_s"] is not None for i in iterations),
        "cached_input_tokens": totals["total_prompt_cache_hit_tokens"],
        "uncached_input_tokens": totals["total_prompt_cache_miss_tokens"],
        "output_tokens": totals["total_completion_tokens"],
        "reasoning_tokens": totals["total_reasoning_tokens"],
        "llm_cost_usd": totals["total_llm_cost_usd"],
        "wall_clock_s": (ended - started).total_seconds(),
        "llm_s": totals["total_llm_latency_s"],
        # Candidates that fail record no solve time and add nothing.
        "train_solve_s": sum(i["total_time_s"] or 0.0 for i in iterations),
    }
    incumbents = [{"iteration": i["iteration"], "train_total_s": i["total_time_s"]}
                  for i in iterations if i["became_train_incumbent"]]
    model = None if returned_baseline else (
        run_dir / "candidates" / f"iter_{selected['iteration']:03d}_{selected['model_id']}.py")
    return row, incumbents, model


def search_runs(logs):
    """Write runs.csv, train_incumbents.csv and the selected models of all search runs."""
    runs, incumbents = [], []
    for llm, (folder, _) in LLMS.items():
        for problem_dir in sorted(p for p in (logs / folder).iterdir() if p.is_dir()):
            for strategy in STRATEGIES:
                for run_dir in sorted((problem_dir / strategy).glob("run_*")):
                    key = {"llm": llm, "problem": problem_dir.name, "strategy": strategy,
                           "run": int(run_dir.name[-2:])}
                    row, run_incumbents, model = search_run(run_dir)
                    runs.append(key | row)
                    incumbents += [key | i for i in run_incumbents]
                    if model:
                        target = (RESULTS / "selected_models" / llm / problem_dir.name
                                  / strategy / f"{run_dir.name}.py")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(model, target)
    write_csv(runs, "runs.csv")
    write_csv(incumbents, "train_incumbents.csv")


def streamllm_runs(logs):
    """Write streamllm_runs.csv. A *_recovery folder replaces the folder it reruns."""
    rows = []
    for llm, (_, prefix) in LLMS.items():
        folders = sorted(logs.glob(prefix + "*"), key=lambda f: f.name.endswith("_recovery"))
        summaries = {path.parent.name: read(path)
                     for folder in folders for path in sorted(folder.glob("*/summary.json"))}
        for name in sorted(summaries):
            s = summaries[name]
            # The selected model is the baseline plus one constraint proposed in the source run.
            streamliner = ""
            if not s["selected_is_baseline"]:
                source_run = logs.joinpath(*Path(s["source_run"]).parts[-2:])
                streamliner = (source_run / "streamliners" / f"{s['selected_model_id']}.txt"
                               ).read_text(encoding="utf-8").strip()
            rows.append({
                "llm": llm,
                "problem": s["problem"],
                "run": int(s["run_label"][-2:]),
                "returned_baseline": s["selected_is_baseline"],
                "test_instances": s["test_instance_count"],
                "test_timeouts": s["test_timeout_count"],
                "baseline_test_s": s["baseline_test_total_time_s"],
                "selected_test_s": s["selected_test_total_time_s"],
                "speedup": s["effective_test_speedup"],
                "streamliner": streamliner,
            })
    write_csv(rows, "streamllm_runs.csv")


def portfolio_diagnostic(logs):
    """Write portfolio_diagnostic.csv: a method raced with the baseline per test instance."""
    rows = []
    # StreamLLM as published: three training-selected streamliners and the baseline.
    for path in sorted((logs / STREAMLLM_PORTFOLIO).glob("*/summary.json")):
        summary = read(path)
        baseline = sum(summary["baseline_times_s"]["test"].values())
        saved = summary["test_primary_virtual_best_time_saved_s"]
        rows.append({"method": "streamllm_portfolio", "problem": path.parent.name[:-7],
                     "run": int(path.parent.name[-2:]), "baseline_test_s": baseline,
                     "portfolio_test_s": baseline - saved})
    # PDR with the same fallback: the baseline time where it is faster or the model fails.
    pdr_runs = (logs / LLMS["deepseek-v4-flash"][0]).glob("*/pdr/run_*/test_summary.json")
    for path in sorted(pdr_runs):
        test = read(path)
        baseline = {i["instance_id"]: i["mean_time_s"]
                    for i in test["test_phase_baseline"]["per_instance"]}
        selected = next(e for e in test["iterations"] if e.get("selected_by_val"))
        model = {}
        if not selected["is_baseline_selection"]:
            model = {i["instance_id"]: i["mean_time_s"]
                     for i in read(path.parent / selected["evaluation_instances_path"])
                     if i["validity_label"] == "valid" and i["solved_repeats"] > 0}
        total = sum(min(time, model.get(instance, time)) for instance, time in baseline.items())
        rows.append({"method": "pdr_with_baseline", "problem": path.parents[2].name,
                     "run": int(path.parent.name[-2:]),
                     "baseline_test_s": sum(baseline.values()), "portfolio_test_s": total})
    for row in rows:
        row["speedup"] = row["baseline_test_s"] / row["portfolio_test_s"]
    write_csv(rows, "portfolio_diagnostic.csv")


if __name__ == "__main__":
    logs = Path(sys.argv[1])
    search_runs(logs)
    streamllm_runs(logs)
    portfolio_diagnostic(logs)
