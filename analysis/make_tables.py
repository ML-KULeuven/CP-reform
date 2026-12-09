"""Regenerate the result tables of the paper and its supplement from results/.

Usage: python analysis/make_tables.py    (writes analysis/out/tab_*.tex)
"""
import math
import random

import numpy as np
import pandas as pd

from common import DEEPSEEK, LLMS, OUT, PROBLEMS, RESULTS, STRATEGIES, gm, gm_by_problem

BOOTSTRAP_SAMPLES = 10_000
SEED = 20260712
# Paired comparisons of the supplement: (strategy, reference).
CONTRASTS = [("elitist", "walk"), ("walk+elitist", "elitist"), ("walk+elitist", "walk"),
             ("pdr", "elitist_x5"), ("eoh_feedback", "eoh"), ("pdr", "pdr_warmstart")]


def row(*cells):
    return " & ".join(cells) + r" \\"


def stack(top, bottom):
    """A two-line column header."""
    return rf"\shortstack{{{top}\\{bottom}}}"


def write_table(name, columns, lines, resize=False):
    """Write a booktabs tabular to analysis/out/<name>.tex."""
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *lines,
             r"\bottomrule", r"\end{tabular}"]
    if resize:
        lines = [r"\resizebox{\linewidth}{!}{%", *lines, "}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def problem_rows(table, columns):
    """One line per problem with the given columns of `table`, a rule, and the "All" line."""
    lines = [row(label, *(f"{table.loc[problem, c]:.2f}" for c in columns))
             for problem, label in (PROBLEMS | {"All": "All"}).items()]
    return lines[:-1] + [r"\midrule", lines[-1]]


def bootstrap_ci(values, rng):
    """95% percentile interval of the GM of per-run values indexed by problem.

    Each resample draws eight problems with replacement and keeps all runs of a drawn problem.
    """
    logs = [np.log(v.to_numpy()) for _, v in values.groupby(level="problem")]
    gms = sorted(math.exp(np.concatenate([rng.choice(logs) for _ in logs]).mean())
                 for _ in range(BOOTSTRAP_SAMPLES))
    last = BOOTSTRAP_SAMPLES - 1
    return gms[math.floor(0.025 * last)], gms[math.ceil(0.975 * last)]


def main_results(runs, rng):
    """Table 2: GM speedup with interval, median, wins and leave-one-problem-out range."""
    stats = {}
    for strategy in STRATEGIES:
        speedup = runs[runs.strategy == strategy].set_index("problem").speedup
        without_one = [gm(speedup.drop(problem)) for problem in PROBLEMS]
        stats[strategy] = {
            "gm": gm(speedup), "ci": bootstrap_ci(speedup, rng), "median": speedup.median(),
            "wins": (speedup > 1).sum(), "runs": len(speedup),
            "range": (min(without_one), max(without_one)),
        }
    best = {key: max(s[key] for s in stats.values()) for key in ("gm", "median", "wins")}

    def bold_if_best(text, key, s):
        return rf"\textbf{{{text}}}" if s[key] == best[key] else text

    labels = STRATEGIES | {"walk+elitist": "Hybrid-(1,1)"}  # this table spells out the sizes
    lines = [row("Strategy", stack("GM speedup", r"{}[95\% CI]"), "Median",
                 stack("Faster than", "baseline"), stack("Leave-one-", "problem-out")),
             r"\midrule"]
    for strategy, s in stats.items():
        lines.append(row(
            rf"\strategy{{{labels[strategy]}}}",
            bold_if_best(r"{:.2f}$\times$ [{:.2f}, {:.2f}]".format(s["gm"], *s["ci"]), "gm", s),
            bold_if_best(rf"{s['median']:.2f}$\times$", "median", s),
            bold_if_best(f"{s['wins']}/{s['runs']}", "wins", s),
            r"{:.2f}--{:.2f}$\times$".format(*s["range"])))
    write_table("tab_main_results", "lrrrr", lines, resize=True)


def paired_ratio(runs, strategy, reference, rng):
    """Table line: speedup ratio of two strategies over their 24 problem-repetition pairs."""
    wide = runs.pivot(index=["problem", "run"], columns="strategy", values="speedup")
    ratio = (wide[strategy] / wide[reference]).droplevel("run")
    better = (ratio > 1 + 1e-6).sum()
    ties = ((ratio - 1).abs() <= 1e-6).sum()
    return row(f"{STRATEGIES[strategy]} vs {STRATEGIES[reference]}",
               r"{:.2f}$\times$ [{:.2f}, {:.2f}]".format(gm(ratio), *bootstrap_ci(ratio, rng)),
               f"{better} / {ties} / {len(ratio) - better - ties}",
               rf"{ratio.median():.2f}$\times$")


def matched_contrasts(runs, rng):
    """Supplement: paired GM ratios between related strategies."""
    lines = [row("Contrast", stack("GM ratio", r"{}[95\% CI]"), stack("Better /", "tie / worse"),
                 "Median"),
             r"\midrule"]
    lines += [paired_ratio(runs, strategy, reference, rng) for strategy, reference in CONTRASTS]
    write_table("tab_matched_contrasts", "lrrr", lines, resize=True)


def problem_strategy_gm(runs):
    """Supplement: GM speedup per strategy and problem, best strategy per problem in bold."""
    table = gm_by_problem(runs).drop("All")
    best = table.max(axis=1)
    lines = [row("Strategy", "Car sequencing", "Vessel loading", "Social golfers", "BIBD", "BACP",
                 "ECC", "Covering array", "Tail assignment"),
             r"\midrule"]
    for strategy, label in STRATEGIES.items():
        cells = [rf"\textbf{{{value:.2f}}}" if value == top else f"{value:.2f}"
                 for value, top in zip(table[strategy], best)]
        lines.append(row(label, *cells))
    write_table("tab_problem_strategy_gm", "lrrrrrrrr", lines, resize=True)


def search_diagnostics(runs):
    """Supplement: solution-valid proposals, tokens and LLM cost per run, by strategy."""
    mean = runs.groupby("strategy").mean(numeric_only=True)
    lines = [row("Policy", stack("Strict-valid", "proposals"), stack("Cached", "input"),
                 stack("Uncached", "input"), r"\shortstack{Output}", stack("Cost", "per run")),
             r"\midrule"]
    for strategy, label in STRATEGIES.items():
        m = mean.loc[strategy]
        lines.append(row(
            label,
            rf"{m.valid_proposals:.1f}\%",  # every run makes 100 proposals
            f"{m.cached_input_tokens / 1e6:.3f}M",
            f"{m.uncached_input_tokens / 1e6:.3f}M",
            f"{m.output_tokens / 1e6:.3f}M",
            rf"\${m.llm_cost_usd:.2f}"))
    write_table("tab_search_diagnostics", "lrrrrr", lines, resize=True)


def pdr_vs_top5(runs):
    """Supplement: GM speedup of PDR and Top-5 per problem, and their ratio."""
    table = gm_by_problem(runs)
    table["ratio"] = table.pdr / table.elitist_x5
    lines = [row("Problem", "PDR", "Top-5", "PDR / Top-5"), r"\midrule"]
    lines += problem_rows(table, ["pdr", "elitist_x5", "ratio"])
    write_table("tab_pdr_top5_by_problem", "lrrr", lines)


def search_cost(runs):
    """Supplement: median search time and absolute test totals per problem."""
    hours = ["wall_clock_s", "llm_s", "train_solve_s"]
    seconds = ["baseline_test_s", "selected_test_s"]
    median = runs.groupby("problem")[hours + seconds].median()
    lines = [r" & \multicolumn{3}{c}{Search, hours per run}"
             r" & \multicolumn{2}{c}{Test total, seconds} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
             row("Problem", "Wall-clock", "LLM", "Solving", "Baseline", "Returned model"),
             r"\midrule"]
    for problem, label in PROBLEMS.items():
        m = median.loc[problem]
        lines.append(row(label, *(f"{m[c] / 3600:.2f}" for c in hours),
                         *(f"{m[c]:.1f}" for c in seconds)))
    # Test totals of different problems are not pooled.
    overall = runs[hours].median() / 3600
    lines += [r"\midrule", row("All", *(f"{overall[c]:.2f}" for c in hours), "--", "--")]
    write_table("tab_search_cost", "lrrrrr", lines)


def other_llms(runs):
    """Supplement: GM speedup per problem for the three strategies run with all three LLMs."""
    table = pd.concat({llm: gm_by_problem(runs[runs.llm == llm]) for llm in LLMS}, axis=1)
    columns = [(llm, strategy) for llm in LLMS for strategy in ("sampling", "pdr", "eoh_feedback")]
    groups = [rf"\multicolumn{{3}}{{c}}{{{label}}}" for label in LLMS.values()]
    lines = [row("", *groups),
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             row("Problem", *["Sampling", "PDR", "EoH+fb"] * 3),
             r"\midrule"]
    write_table("tab_other_llms", "lrrrrrrrrr", lines + problem_rows(table, columns))


def streamllm_other_llms(streamllm):
    """Supplement: GM speedup of StreamLLM-single per problem and LLM."""
    table = gm_by_problem(streamllm, "llm")
    lines = [row("", r"\multicolumn{3}{c}{StreamLLM-single}"), r"\cmidrule(lr){2-4}",
             row("Problem", *LLMS.values()), r"\midrule"]
    write_table("tab_other_llms_streamllm", "lrrr", lines + problem_rows(table, list(LLMS)))


def streamllm_comparison(runs, streamllm):
    """Main paper: StreamLLM-single against EoH + feedback and PDR (DeepSeek), GM per problem."""
    search = gm_by_problem(runs)
    methods = {"StreamLLM-single": gm_by_problem(streamllm, "llm")[DEEPSEEK],
               "EoH + feedback": search.eoh_feedback,
               r"\strategy{PDR}": search.pdr}
    best = max(gms["All"] for gms in methods.values())
    lines = [row("Method", "Car", "Vessel", "Golf", "BIBD", "BACP", "ECC", "CA", "Tail", "All"),
             r"\midrule"]
    for method, gms in methods.items():
        overall = f"{gms['All']:.2f}"
        if gms["All"] == best:
            overall = rf"\textbf{{{overall}}}"
        lines.append(row(method, *(f"{gms[problem]:.2f}" for problem in PROBLEMS), overall))
    lines.insert(3, r"\dashedmidrule")  # between StreamLLM-single and the two strategies
    write_table("tab_streamllm_comparison", r"@{}l cccccccc @{\hspace{5pt}} c@{}", lines,
                resize=True)


def portfolio_diagnostic():
    """Supplement text: GM speedup when a method is raced with the baseline on each instance."""
    diagnostic = pd.read_csv(RESULTS / "portfolio_diagnostic.csv")
    speedup = diagnostic.groupby("method").speedup.agg(gm)
    lines = [row("Method", "GM speedup"), r"\midrule",
             row("StreamLLM portfolio", f"{speedup.streamllm_portfolio:.2f}"),
             row("PDR with baseline fallback", f"{speedup.pdr_with_baseline:.2f}")]
    write_table("tab_portfolio_diagnostic", "lr", lines)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs = pd.read_csv(RESULTS / "runs.csv")
    streamllm = pd.read_csv(RESULTS / "streamllm_runs.csv")
    deepseek = runs[runs.llm == DEEPSEEK]

    # The paper drew all intervals from one random stream: the ten strategies, then each
    # strategy against Sampling (not reported), then the six contrasts. Keeping that order
    # reproduces the published intervals digit for digit.
    rng = random.Random(SEED)
    main_results(deepseek, rng)
    for strategy in list(STRATEGIES)[1:]:
        paired_ratio(deepseek, strategy, "sampling", rng)
    matched_contrasts(deepseek, rng)

    problem_strategy_gm(deepseek)
    search_diagnostics(deepseek)
    pdr_vs_top5(deepseek)
    search_cost(deepseek)
    other_llms(runs)
    streamllm_other_llms(streamllm)
    streamllm_comparison(deepseek, streamllm)
    portfolio_diagnostic()
