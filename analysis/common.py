"""Names and helpers shared by make_tables.py and make_figures.py."""
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parent / "out"

# Name in results/ and in the code: name in the paper. Both dictionaries follow the paper's order.
STRATEGIES = {
    "sampling": "Sampling",
    "walk": "Last-1",
    "elitist": "Top-1",
    "elitist_x5": "Top-5",
    "walk+elitist": "Hybrid",
    "full_history": "Full-history",
    "pdr": "PDR",
    "pdr_warmstart": "PDR warm-start",
    "eoh": "EoH",
    "eoh_feedback": "EoH + feedback",
}
PROBLEMS = {
    "csplib-prob001-car-sequencing": "Car sequencing",
    "csplib-prob008-vessel-loading": "Vessel loading",
    "csplib-prob010-social-golfers": "Social golfers",
    "csplib-prob028-balanced-incomplete-block-design": "BIBD",
    "csplib-prob030-balanced-academic-curriculum-problem": "BACP",
    "csplib-prob036-fixed-length-error-correction-codes": "Error-correction codes",
    "csplib-prob045-covering-array": "Covering arrays",
    "csplib-prob115-tail-assignment": "Tail assignment",
}
LLMS = {
    "deepseek-v4-flash": "DeepSeek V4 Flash",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "gpt-6-luna": "GPT-6 Luna",
}
DEEPSEEK = "deepseek-v4-flash"


def gm(values):
    """Geometric mean."""
    return float(np.exp(np.mean(np.log(values))))


def gm_by_problem(runs, column="strategy"):
    """GM speedup per problem (rows) and per value of `column`, plus an "All" row over all runs."""
    table = runs.pivot_table(index="problem", columns=column, values="speedup", aggfunc=gm)
    table.loc["All"] = runs.groupby(column).speedup.agg(gm)
    return table
