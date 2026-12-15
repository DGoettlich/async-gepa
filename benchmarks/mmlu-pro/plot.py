# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Plot the saved MMLU-Pro measurements without running the models."""

import json
from itertools import accumulate, pairwise
from math import ceil
from pathlib import Path
from statistics import fmean, stdev

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts/mmlu-pro"
METHODS = [("batched", "Batched GEPA", "#235BBC"), ("async", "AsyncGEPA", "#D83140")]
INK = "#34435A"
SHADE = "#FFD998"
BUDGET = 1_000


def canvas(n=1, bars=False):
    fig, axes = plt.subplots(1, n, figsize=(5, 2.6), sharey=True, squeeze=False)
    fig.subplots_adjust(
        left=0.24 if bars else 0.164, right=0.964, top=0.934, bottom=0.26 if bars else 0.355, wspace=0.15
    )
    return fig, axes[0]


def legend(fig, *, markers=None, reflection=False):
    handles = [Patch(color=color, label=name) for _, name, color in METHODS]
    if markers:
        handles = [
            plt.Line2D([], [], marker=marker, color=color, linestyle="none", markersize=7, label=name)
            for (_, name, color), marker in zip(METHODS, markers, strict=True)
        ]
    if reflection:
        handles.append(Patch(color=SHADE, label="Reflection"))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.536, 0.008),
        frameon=False,
        ncol=len(handles),
        fontsize=8.8,
        handlelength=1.35,
        columnspacing=1.6,
    )


def time_to_budget(run):
    return run["evaluations"][BUDGET - 1][1] / 60


def pareto(runs):
    fig, (ax,) = canvas()
    points = [(r["seconds"] / 60, r["mean_accuracy"]) for r in runs]
    minutes, accuracy = points[0]
    limit = 30 * ceil(max(t for t, _ in points) / 30)
    low = min(50, 5 * int((min(s for _, s in points) - 4) // 5))
    high = max(70, 5 * ceil((max(s for _, s in points) + 5) / 5))
    ax.set(
        xlim=(0, limit),
        ylim=(low, high),
        xticks=range(0, limit + 1, limit // 6),
        yticks=range(low, high + 1, 5),
        xlabel="Optimization time (min)",
        ylabel="Test accuracy",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.fill_between([0, minutes], accuracy, high, color="#FFF0EE", lw=0, zorder=0)
    ax.grid(axis="y")
    markers = ["D", "o"]
    for point, run, (_, _, color), marker in zip(points, runs, METHODS, markers, strict=True):
        ax.errorbar(*point, yerr=run["sd_accuracy"], fmt="none", color=color, capsize=4, lw=1.5)
        ax.scatter(*point, s=84, c=color, marker=marker, edgecolor="white", lw=1.2, zorder=5)
    # Anchor the faster / better directions at the batched result.
    for target in [(minutes * 2 / 3, accuracy), (minutes, accuracy + 0.3 * (high - low))]:
        ax.annotate(
            "",
            target,
            (minutes, accuracy + runs[0]["sd_accuracy"]) if target[0] == minutes else points[0],
            arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.05, "shrinkA": 7, "shrinkB": 0},
        )
    ax.annotate(
        "Faster", (minutes * 5 / 6, accuracy), xytext=(0, -10), textcoords="offset points", ha="center", fontsize=8.8
    )
    ax.annotate(
        "Better",
        (minutes, accuracy + 0.21 * (high - low)),
        xytext=(7, 0),
        textcoords="offset points",
        va="center",
        fontsize=8.8,
    )
    legend(fig, markers=markers)
    return fig


def bars(values, label):
    fig, (ax,) = canvas(bars=True)
    ax.set(yticks=[1, 0], yticklabels=[name for _, name, _ in METHODS], ylim=(-0.55, 1.55), xlabel=label)
    ax.grid(axis="x")
    ax.axvline(0, color="#98A8BC", lw=0.9)
    ax.barh([1, 0], values, height=0.49, color=[color for _, _, color in METHODS])
    return fig, ax


def speed(runs):
    times = [time_to_budget(run) for run in runs]
    fig, ax = bars(times, f"Time to {BUDGET:,} evaluations (min)")
    ax.set_xlim(0, 1.1 * max(times))
    return fig


def test_accuracy(runs):
    means = [run["mean_accuracy"] for run in runs]
    fig, ax = bars(means, "Test accuracy")
    ax.errorbar(means, [1, 0], xerr=[run["sd_accuracy"] for run in runs], fmt="none", color=INK, capsize=4)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    return fig


def validation(runs):
    fig, (ax,) = canvas()
    scores = []
    for run, (_, _, color) in zip(runs, METHODS, strict=True):
        times, values = zip(*run["validation"], strict=True)
        best = list(accumulate([100 * v for v in values], max))
        scores.extend(best)
        ax.step([t / 60 for t in times], best, where="post", color=color, lw=2)
    ax.set(
        xlim=(0, 5 * ceil(max(r["seconds"] for r in runs) / 300)),
        ylim=(min(59, min(scores) - 1), max(82, max(scores) + 2)),
        ylabel="Best validation accuracy",
        xlabel="Optimization time (min)",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.grid(axis="y")
    legend(fig)
    return fig


def utilization(runs):
    fig, axes = canvas(2)
    times = [run["seconds"] / 60 for run in runs]
    limit = 10 * ceil(max(times) / 10)
    for i, (ax, run, (_, _, color)) in enumerate(zip(axes, runs, METHODS, strict=True)):
        for start, stop in run["reflections"]:
            ax.axvspan(start / 60, stop / 60, color=SHADE, lw=0, zorder=0)
        samples = [(t / 60, value) for t, value in run["gpu"]]
        ax.plot(*zip(*samples, strict=True), color=color, lw=1)
        # Mark when the other scheduler finished optimization.
        ax.axvline(times[1 - i], color="white", lw=4.2, zorder=5)
        ax.axvline(times[1 - i], color=METHODS[1 - i][2], lw=1.9, ls=(0, (3, 2)), zorder=6)
        ax.set(xlim=(0, limit + 2), xticks=[0, limit // 2, limit], ylim=(-4, 104), yticks=[0, 50, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.grid(axis="y")
    axes[0].set_ylabel("GPU utilization")
    fig.text(0.564, 0.183, "Optimization time (min)", ha="center")
    legend(fig, reflection=True)
    return fig


def gpu_time_fractions(run):
    """Estimate the share of optimization time spent waiting for reflection or busy."""
    # Merge overlapping requests so simultaneous reflections count only once.
    intervals = []
    for start, stop in sorted(run["reflections"]):
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], stop)
        else:
            intervals.append([start, stop])

    # Assign each interval between samples to its nearest reading.
    duration = run["seconds"]
    samples = run["gpu"]
    boundaries = [0, *((a + b) / 2 for (a, _), (b, _) in pairwise(samples)), duration]
    waiting = busy = 0.0
    for (left, right), (_, utilization) in zip(pairwise(boundaries), samples, strict=True):
        if utilization > 0:
            busy += right - left
        else:
            waiting += sum(max(0, min(right, stop) - max(left, start)) for start, stop in intervals)
    return waiting / duration, busy / duration


def reflection_wait(runs):
    fig, (ax,) = canvas(bars=True)
    fig.subplots_adjust(bottom=0.355)
    waiting, busy = zip(*(gpu_time_fractions(run) for run in runs), strict=True)
    ax.set(
        yticks=[1, 0],
        yticklabels=[name for _, name, _ in METHODS],
        ylim=(-0.55, 1.55),
        xlim=(0, 1),
        xlabel="Fraction of optimization time",
    )
    ax.xaxis.set_major_formatter("{x:g}")
    ax.barh([1, 0], waiting, height=0.49, color="#525963", label="GPU waiting for reflection")
    ax.barh([1, 0], busy, left=waiting, height=0.49, color="#E1E4E8", label="GPU busy")
    ax.axvline(0, color="#98A8BC", lw=0.9)
    fig.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.54, 0.008), frameon=False, fontsize=8.8, handlelength=1.35)
    return fig


def main():
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.labelpad": 6,
            "xtick.major.pad": 6,
            "ytick.major.pad": 7,
            "axes.axisbelow": True,
            "grid.color": "#E3E9F0",
            "grid.linewidth": 0.75,
        }
    )
    tests = json.loads((ARTIFACTS / "test.json").read_text())
    runs = []
    for key, _, _ in METHODS:
        run = json.loads((ARTIFACTS / f"{key}.json").read_text())
        accuracies = [100 * repeat["accuracy"] for repeat in tests[key]]
        runs.append(dict(run, mean_accuracy=fmean(accuracies), sd_accuracy=stdev(accuracies)))
    for name, plot in [
        ("pareto", pareto),
        ("gpu", utilization),
        ("reflection-wait", reflection_wait),
        ("speed", speed),
        ("validation", validation),
        ("test", test_accuracy),
    ]:
        fig = plot(runs)
        fig.savefig(ARTIFACTS / f"{name}.png", dpi=324)
        plt.close(fig)


if __name__ == "__main__":
    main()
