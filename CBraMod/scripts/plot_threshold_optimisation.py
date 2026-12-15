import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = {
    "baseline": "Non-overlapping baseline",
    "last": "Last second",
    "centre": "Central second",
    "mean": "Mean aggregation",
    "maximum": "Maximum aggregation",
}


def plot_threshold_optimisation(results_dir):
    """
    Visualise the effect of the classification threshold on sample-based
    and event-based metrics for each temporal aggregation method.

    Parameters
    ----------
    results_dir : Path
        Directory containing the validation threshold search results.
    """
    results_dir = Path(results_dir)

    # Load the complete threshold search and the selected configurations
    df = pd.read_csv(results_dir / "dataset_metrics.csv")
    best = pd.read_csv(results_dir / "best_per_method.csv")
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    def plot_metric(column, ylabel, title, filename, ylim=None):
        """Plot a performance metric against the classification threshold."""
        fig, ax = plt.subplots(figsize=(10, 5))

        for method, label in METHODS.items():
            subset = df[df["method"] == method]
            subset = subset.sort_values("threshold")
            (line,) = ax.plot(
                subset["threshold"], subset[column], label=label, linewidth=1.5
            )

            # Highlight the selected validation operating point.
            # Selection is based on event F1, not necessarily this metric.
            selected = best[best["method"] == method]
            ax.scatter(
                selected["threshold"],
                selected[column],
                color=line.get_color(),
                edgecolors="black",
                s=65,
                zorder=5,
            )

        # Thresholds span several orders of magnitude
        ax.set_xscale("log")
        ax.set_xlabel("Classification threshold")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(ylim)

        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / f"{filename}.png", dpi=300, bbox_inches="tight")

        plt.close(fig)

    # Define the sample-based and event-based metrics to visualise
    metrics = [
        (
            "event_f1",
            "Event-based F1-score",
            "Event-based F1 versus threshold",
        ),
        (
            "sample_f1",
            "Sample-based F1-score",
            "Sample-based F1 versus threshold",
        ),
        (
            "event_sensitivity",
            "Event sensitivity",
            "Event sensitivity versus threshold",
        ),
        (
            "event_precision",
            "Event precision",
            "Event precision versus threshold",
        ),
        (
            "sample_sensitivity",
            "Sample sensitivity",
            "Sample sensitivity versus threshold",
        ),
        (
            "sample_precision",
            "Sample precision",
            "Sample precision versus threshold",
        ),
    ]

    for column, ylabel, title in metrics:
        plot_metric(column, ylabel, title, column, ylim=(0, 1.05))

    # False alarm rates are not bounded between zero and one
    plot_metric(
        "false_alarms_per_day",
        "False alarms per day",
        "False alarms versus threshold",
        "false_alarms",
    )

    # Visualise the trade-off between seizure detection sensitivity
    # and false alarms as the classification threshold varies
    fig, ax = plt.subplots(figsize=(10, 6))

    for method, label in METHODS.items():
        subset = df[df["method"] == method]
        subset = subset.sort_values("threshold")

        (line,) = ax.plot(
            subset["false_alarms_per_day"],
            subset["event_sensitivity"],
            marker=".",
            markersize=3,
            linewidth=1,
            label=label,
        )

        # Highlight the operating point selected during validation
        selected = best[best["method"] == method]
        ax.scatter(
            selected["false_alarms_per_day"],
            selected["event_sensitivity"],
            color=line.get_color(),
            edgecolors="black",
            s=80,
            zorder=5,
        )

    ax.set_xlabel("False alarms per day")
    ax.set_ylabel("Event sensitivity")
    ax.set_title("Seizure detection performance trade-off")

    # A symmetric logarithmic scale accommodates zero false alarms
    # while displaying rates spanning several orders of magnitude
    ax.set_xscale("symlog", linthresh=1)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        plots_dir / "sensitivity_vs_false_alarms.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    # Compare configurations at the original classification threshold
    # with those selected through validation optimisation
    original = df[np.isclose(df["threshold"], 0.5, rtol=0, atol=1e-12)]

    print("\n=== Original threshold of 0.5 ===")
    print(original.to_string(index=False))
    print("\n=== Optimised configurations ===")
    print(best.to_string(index=False))
    print("\nPlots saved to:", plots_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    plot_threshold_optimisation(args.results_dir)
