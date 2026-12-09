"""Regenerate Figures 2 to 5 of the paper and the supplement's distribution figure from results/.

Usage: python analysis/make_figures.py    (writes analysis/out/fig_*.pdf)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import DEEPSEEK, OUT, PROBLEMS, RESULTS, STRATEGIES, gm

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
    "pdf.fonttype": 42,  # embed TrueType fonts, not Type 3
    "hatch.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Figures 2 and 3 share a colour within a strategy family.
# strategy: (colour, hatch in Figure 2, marker in Figure 3, line style in Figure 3)
FAMILY_STYLES = {
    "sampling": ("#7F7F7F", "", "o", "-"),
    "walk": ("#A6CEE3", "", "s", "-"),
    "elitist": ("#1F78B4", "", "^", "-"),
    "elitist_x5": ("#08306B", "", "v", "-"),
    "walk+elitist": ("#A6CEE3", "xx", "D", "--"),
    "full_history": ("#AA3377", "", "P", "-"),
    "pdr": ("#009988", "", "*", "-"),
    "pdr_warmstart": ("#009988", "//", "X", "--"),
    "eoh": ("#EE7733", "", "h", "-"),
    "eoh_feedback": ("#EE7733", "//", "p", "--"),
}
# Figure 4 and the supplement figure use one colour per strategy.
COLORS = {
    "sampling": "#1b9e77", "walk": "#7570b3", "elitist": "#1f78b4", "elitist_x5": "#17becf",
    "walk+elitist": "#d95f02", "full_history": "#e7298a", "pdr": "#66a61e",
    "pdr_warmstart": "#a6761d", "eoh": "#e6ab02", "eoh_feedback": "#6a3d9a",
}
GRID, SLATE, INK = "#e2e8f0", "#475569", "#111827"
DASHED = {"color": SLATE, "linewidth": 0.8, "linestyle": (0, (3, 3))}  # the baseline at 1x
COLUMN_WIDTH = 3.25  # inches, one column of the paper
LARGER_LABELS = {"font.size": 9.5, "axes.labelsize": 9.5}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def speedup_by_problem(runs):
    """Figure 2: GM test speedup per problem and strategy, with the geometric SD over three runs."""
    logs = np.log(runs.speedup).groupby([runs.problem, runs.strategy])
    mean, sd = logs.mean().unstack(), logs.std().unstack()
    bars = {"value": np.exp(mean), "low": np.exp(mean - sd), "high": np.exp(mean + sd)}
    problems = mean.mean(axis=1).sort_values(ascending=False).index  # by GM over all runs
    labels = PROBLEMS | {"csplib-prob036-fixed-length-error-correction-codes": "ECC",
                         "csplib-prob045-covering-array": "Covering array"}
    # One covering-array interval reaches 155.6x. The axis stops at 16x, and intervals
    # that leave the axis continue a little past its edge.
    y_min, y_max = 0.25, 16.0
    group_width = 0.86
    bar_width = group_width / len(STRATEGIES)

    def beyond_axis(x, edge, end):
        ax.plot([x, x], [edge, end], color=INK, linewidth=0.65, clip_on=False, zorder=6)
        ax.plot([x - 0.11 * bar_width, x + 0.11 * bar_width], [end, end],
                color=INK, linewidth=0.65, clip_on=False, zorder=6)

    fig, ax = plt.subplots(figsize=(6.1, 2.35))
    for k, (strategy, (color, hatch, _, _)) in enumerate(FAMILY_STYLES.items()):
        x = np.arange(len(problems)) - group_width / 2 + (k + 0.5) * bar_width
        value, low, high = (bars[b].loc[problems, strategy].to_numpy()
                            for b in ("value", "low", "high"))
        ax.bar(x, value - y_min, bottom=y_min, width=0.9 * bar_width, color=color, hatch=hatch,
               edgecolor="#30343B", linewidth=0.3, zorder=3)
        ax.errorbar(x, value, yerr=[value - low.clip(min=y_min), high.clip(max=y_max) - value],
                    fmt="none", ecolor=INK, elinewidth=0.65, capsize=1.6, capthick=0.65, zorder=5)
        for xi in x[low < y_min]:
            beyond_axis(xi, y_min, y_min / 1.065)
        for xi, top in zip(x[high > y_max], high[high > y_max]):
            beyond_axis(xi, y_max, y_max * 1.065)
            ax.annotate(f"{top:.1f}x", xy=(xi, y_max * 1.065), xytext=(0, 1.5),
                        textcoords="offset points", ha="center", va="bottom", color=INK,
                        annotation_clip=False)

    ax.set_yscale("log", base=2)
    ticks = [0.25, 0.5, 1, 2, 4, 8, 16]
    ax.set_yticks(ticks, [f"{t:g}x" for t in ticks])
    ax.set_ylim(y_min, y_max)
    ax.set_ylabel("Held-out test speedup")
    ax.set_xticks(range(len(problems)), [labels[p] for p in problems], rotation=22, ha="right")
    ax.set_xlim(-0.55, len(problems) - 0.45)
    ax.axhline(1.0, **DASHED)
    ax.grid(axis="y", color=GRID, linewidth=0.55, zorder=0)
    handles = [Patch(facecolor=color, hatch=hatch, edgecolor="#30343B", linewidth=0.35,
                     label=STRATEGIES[strategy])
               for strategy, (color, hatch, _, _) in FAMILY_STYLES.items()]
    ax.legend(handles=handles, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5),
              borderaxespad=0.0, labelspacing=0.42, handlelength=0.9, handletextpad=0.35)
    fig.subplots_adjust(left=0.09, right=0.76, bottom=0.31, top=0.87)
    save(fig, "fig_speedup_by_problem")


def train_incumbent_curve(runs):
    """Figure 3: GM training speedup of the current incumbent over iterations, per strategy."""
    key = ["problem", "strategy", "run"]
    incumbents = pd.read_csv(RESULTS / "train_incumbents.csv")
    incumbents = incumbents[incumbents.llm == DEEPSEEK]
    # One row per run, one column per iteration; column 0 holds the baseline total.
    totals = incumbents.pivot(index=key, columns="iteration", values="train_total_s")
    totals = totals.reindex(index=pd.MultiIndex.from_frame(runs[key]), columns=range(101))
    totals[0] = runs.baseline_train_s.to_numpy()
    best = totals.cummin(axis=1).ffill(axis=1)
    speedup = best.rdiv(best[0], axis=0).drop(columns=0)
    curves = np.exp(np.log(speedup).groupby(level="strategy").mean())

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.50))
    for k, (strategy, (color, _, marker, linestyle)) in enumerate(FAMILY_STYLES.items()):
        # Markers every 14 iterations, shifted per strategy so they do not stack.
        ax.plot(curves.columns, curves.loc[strategy], color=color, linestyle=linestyle,
                linewidth=1.3, marker=marker, markersize=4.2, markeredgewidth=0.0,
                markevery=(k * 14 // 10, 14), label=STRATEGIES[strategy])
    ax.axhline(1.0, **DASHED)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("GM train speedup")
    ax.set_xlim(1, 100)
    ax.set_ylim(0.68, 2.62)  # room below 1.0 for the legend
    ax.set_yticks([1.0, 1.4, 1.8, 2.2, 2.6])
    ax.grid(color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    short = {"Full-history": "Full hist.", "PDR warm-start": "PDR-warm", "EoH + feedback": "EoH+fb"}
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9]  # legends fill by column; this reads by row
    ax.legend([handles[i] for i in order], [short.get(labels[i], labels[i]) for i in order],
              ncol=5, fontsize=8.0, frameon=True, facecolor="white", edgecolor="none",
              framealpha=1.0, loc="lower center", bbox_to_anchor=(0.5, 0.015), columnspacing=0.12,
              handlelength=0.80, handletextpad=0.18, labelspacing=0.10, borderpad=0.12,
              borderaxespad=0.0)
    fig.tight_layout(pad=0.2)
    save(fig, "fig_train_incumbent_curve")


@matplotlib.rc_context(LARGER_LABELS)
def cost_vs_speedup(runs):
    """Figure 4: mean LLM cost per run against GM test speedup, per strategy."""
    cost = runs.groupby("strategy").llm_cost_usd.mean()
    speedup = runs.groupby("strategy").speedup.agg(gm)
    # strategy: (label offset from its point, in points; horizontal alignment), placed by hand
    label_offsets = {
        "sampling": ((-9, 7), "right"),
        "walk": ((34, -14), "left"),
        "elitist": ((16, 20), "left"),
        "elitist_x5": ((-18, 18), "right"),
        "walk+elitist": ((-18, -17), "right"),
        "full_history": ((-2, 22), "right"),
        "pdr": ((9, 3), "left"),
        "pdr_warmstart": ((0, -30), "center"),
        "eoh": ((9, -14), "left"),
        "eoh_feedback": ((-9, 10), "right"),
    }
    leader = {"arrowstyle": "-", "color": "#cbd5e1", "linewidth": 0.6, "shrinkA": 1, "shrinkB": 3}
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.10))
    for strategy in cost.sort_values().index:
        point = (cost[strategy], speedup[strategy])
        offset, align = label_offsets[strategy]
        ax.scatter(*point, s=30, color=COLORS[strategy], edgecolor="white", linewidth=0.4, zorder=3)
        # The PDR label sits next to its point and needs no leader line.
        ax.annotate(STRATEGIES[strategy], point, xytext=offset, textcoords="offset points",
                    ha=align, fontsize=8.0, color="#334155",
                    arrowprops=None if strategy == "pdr" else leader)
    ax.set_xlabel("Mean LLM cost per search (USD)")
    ax.set_ylabel("Test speedup GM")
    ax.set_xlim(0.10, 0.19)
    ax.set_ylim(1.35, 2.45)
    ax.grid(color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_cost_vs_speedup")


@matplotlib.rc_context(LARGER_LABELS)
def selection_ablation(runs):
    """Figure 5: GM test speedup when returning the last training incumbent or the validated model."""
    by_strategy = runs.groupby("strategy")[["speedup_train_selected", "speedup"]].agg(gm)
    by_strategy = by_strategy.loc[list(STRATEGIES)]
    x = np.arange(len(STRATEGIES))
    width = 0.38
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.98))
    for offset, column, color, label in [
            (-width / 2, "speedup_train_selected", "#77AADD", "Training-selected"),
            (width / 2, "speedup", "#EE8866", "Validation-selected")]:
        ax.bar(x + offset, by_strategy[column] - 1.0, bottom=1.0, width=width, color=color,
               edgecolor="white", linewidth=0.35, label=label, zorder=3)
    ax.axhline(1.0, **DASHED)
    ax.set_xticks(x, STRATEGIES.values(), rotation=31, ha="right", rotation_mode="anchor",
                  style="italic")
    ax.set_ylabel("Held-out speedup")
    ax.set_ylim(1.0, 1.05 * by_strategy.max().max())
    ax.set_xlim(-0.55, len(STRATEGIES) - 0.45)
    ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              columnspacing=0.9, handlelength=1.0, borderaxespad=0.0)
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.2)
    save(fig, "fig_selection_ablation")


@matplotlib.rc_context({"font.sans-serif": ["DejaVu Sans"], "font.size": 8, "axes.labelsize": 8,
                        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.6,
                        "savefig.pad_inches": 0.1})
def speedup_distribution(runs):
    """Supplement: test speedup of every run by strategy; runs above 10x are listed on the right."""
    timeout = {"marker": "^", "facecolors": "none", "edgecolors": "#9A6A2F", "s": 18,
               "linewidth": 0.75}
    fig = plt.figure(figsize=(6.9, 3.8))
    grid = fig.add_gridspec(1, 2, width_ratios=(5.6, 1.25), wspace=0.04)
    ax = fig.add_subplot(grid[0, 0])
    outliers = fig.add_subplot(grid[0, 1], sharey=ax)
    groups = [runs[runs.strategy == s].sort_values(["problem", "run"]) for s in STRATEGIES]
    positions = range(1, len(groups) + 1)
    boxes = ax.boxplot([np.log2(g.speedup) for g in groups], positions=positions,
                       orientation="horizontal", widths=0.58, patch_artist=True, showfliers=False,
                       medianprops={"color": INK, "linewidth": 1.2},
                       whiskerprops={"color": "#64748b", "linewidth": 0.8},
                       capprops={"color": "#64748b", "linewidth": 0.8})
    for box, position, strategy, group in zip(boxes["boxes"], positions, STRATEGIES, groups):
        color = COLORS[strategy]
        box.set(facecolor=color, edgecolor=color, alpha=0.28)
        plain = {"marker": "o", "color": color, "s": 11, "linewidth": 0.2, "edgecolor": "white"}
        heights = position + np.linspace(-0.22, 0.22, len(group))
        for y, speedup, status in zip(heights, group.speedup, group.test_status):
            marker = timeout if status == "timeout_instance" else plain
            if speedup > 10:
                outliers.scatter(0.12, y, **marker, alpha=0.88, zorder=3)
                outliers.text(0.23, y, f"{speedup:.1f}x", ha="left", va="center", fontsize=5.4,
                              color=SLATE)
            else:
                ax.scatter(np.log2(speedup), y, **marker, alpha=0.88, zorder=3)
        ax.scatter(np.log2(gm(group.speedup)), position, marker="D", facecolor="white",
                   edgecolor=INK, linewidth=0.8, s=24, zorder=4)

    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10]
    ax.set_xticks(np.log2(ticks), [f"{t:g}x" for t in ticks])
    ax.set_xlim(np.log2(0.1), np.log2(10))
    ax.axvline(0.0, **DASHED)  # the axis is in log2
    ax.set_yticks(positions, STRATEGIES.values())
    ax.invert_yaxis()
    ax.set_xlabel("Baseline-relative PAR2 test speedup (log scale)")
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    outliers.set_xlim(0, 1)
    outliers.set_xticks([])
    outliers.tick_params(axis="y", left=False, labelleft=False)
    outliers.set_title("Outliers >10x", fontsize=7, pad=5)
    outliers.spines["left"].set(color="#cbd5e1", linewidth=0.7)
    outliers.spines["bottom"].set_visible(False)
    # No DeepSeek run returned an incorrect model, so that marker appears in the legend only.
    handles = [
        Line2D([0], [0], marker="D", linestyle="None", markerfacecolor="white",
               markeredgecolor=INK, markersize=5, label="Geometric mean"),
        Line2D([0], [0], marker="^", linestyle="None", markerfacecolor="none",
               markeredgecolor="#9A6A2F", markersize=5, label="Timed out"),
        Line2D([0], [0], marker="x", linestyle="None", color="#9B4A4A", markersize=5,
               label="Incorrect/UNSAT"),
    ]
    ax.legend(handles=handles, ncol=3, frameon=False, loc="lower center",
              bbox_to_anchor=(0.62, 1.005))
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.13, top=0.9)
    save(fig, "fig_speedup_distribution")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs = pd.read_csv(RESULTS / "runs.csv")
    deepseek = runs[runs.llm == DEEPSEEK]
    speedup_by_problem(deepseek)
    train_incumbent_curve(deepseek)
    cost_vs_speedup(deepseek)
    selection_ablation(deepseek)
    speedup_distribution(deepseek)
