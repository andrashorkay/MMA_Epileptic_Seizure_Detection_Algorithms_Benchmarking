import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# different methods for aggregating predictions across the stride window
METHODS = {
    "baseline": "Baseline",
    "last": "Last second",
    "centre": "Central second",
    "mean": "Mean",
    "maximum": "Maximum",
}


# general purpose plotting function for multistride evaluation results
def plot_multistride_evaluation(results_dir):
    results_dir = Path(results_dir)
    df = pd.read_csv(results_dir / "dataset_metrics.csv")
    best = pd.read_csv(results_dir / "best_per_stride_method.csv")
    best_stride = pd.read_csv(results_dir / "best_per_stride.csv")

    if df.empty or best.empty or best_stride.empty:
        raise ValueError("Evaluation CSVs must not be empty.")
    if best.duplicated(["stride", "method"]).any():
        raise ValueError("Expected one selected threshold per stride and method.")
    if best_stride.duplicated(["stride"]).any():
        raise ValueError("Expected one selected configuration per stride.")

    strides = sorted(df["stride"].unique())
    methods = [m for m in METHODS if m in df["method"].unique()]
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(METHODS, plt.get_cmap("tab10").colors))

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(plots_dir / f"{filename}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def heatmap(metric, title, filename, is_score=True):
        # Use the threshold selected by event F1 for each pair,
        # not a separately optimised threshold for this metric.
        matrix = best.pivot(index="method", columns="stride", values=metric)
        matrix = matrix.reindex(index=methods, columns=strides)
        values = matrix.to_numpy(dtype=float)

        fig, ax = plt.subplots(figsize=(9, 4.8))
        cmap = plt.get_cmap("viridis" if is_score else "magma_r").copy()
        cmap.set_bad("#e6e6e6")
        image = ax.imshow(
            np.ma.masked_invalid(values),
            cmap=cmap,
            aspect="auto",
            vmin=0,
            vmax=1 if is_score else None,
        )

        for i in range(len(methods)):
            for j in range(len(strides)):
                value = values[i, j]
                if not np.isfinite(value):
                    ax.text(j, i, "—", ha="center", va="center", color="gray")
                    continue
                r, g, b, _ = cmap(image.norm(value))
                luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
                ax.text(
                    j,
                    i,
                    f"{value:.3f}" if is_score else f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="black" if luminance > 0.55 else "white",
                )

        ax.set_xticks(np.arange(len(strides)), labels=strides)
        ax.set_yticks(np.arange(len(methods)), labels=[METHODS[m] for m in methods])
        ax.set_xlabel("Stride [s]")
        ax.set_ylabel("Aggregation method")
        ax.set_title(title + "\nAt event-F1-selected thresholds")
        fig.colorbar(image, ax=ax, label="Score" if is_score else "False alarms/day")
        save(fig, filename)

    heatmap("event_f1", "Event-based F1", "heatmap_event_f1")
    heatmap("sample_f1", "Sample-based F1", "heatmap_sample_f1")
    heatmap("event_sensitivity", "Event sensitivity", "heatmap_event_sensitivity")
    heatmap("event_precision", "Event precision", "heatmap_event_precision")
    heatmap(
        "false_alarms_per_day",
        "False alarms per day",
        "heatmap_false_alarms",
        is_score=False,
    )

    # Threshold curves: one panel per stride, retaining all tested thresholds.
    def threshold_curves(metric, ylabel, filename, is_score=True):
        ncols = min(3, len(strides))
        nrows = (len(strides) + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(5 * ncols, 3.8 * nrows),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for ax, stride in zip(axes.flat, strides):
            for method in methods:
                subset = df[(df["stride"] == stride) & (df["method"] == method)]
                subset = subset.sort_values("threshold")
                if subset.empty:
                    continue
                ax.plot(
                    subset["threshold"],
                    subset[metric],
                    color=colors[method],
                    label=METHODS[method],
                    linewidth=1.4,
                )
                selected = best[(best["stride"] == stride) & (best["method"] == method)]
                ax.scatter(
                    selected["threshold"],
                    selected[metric],
                    color=colors[method],
                    edgecolors="black",
                    s=35,
                    zorder=4,
                )
            ax.set_xscale("log")
            if is_score:
                ax.set_ylim(0, 1.05)
            else:
                ax.set_yscale("symlog", linthresh=1)
            ax.set_title(f"Stride {stride:g} s")
            ax.grid(alpha=0.2)
        for ax in list(axes.flat)[len(strides) :]:
            ax.set_visible(False)
        handles = [
            plt.Line2D([0], [0], color=colors[m], label=METHODS[m]) for m in methods
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=len(methods),
            bbox_to_anchor=(0.5, 0.99),
        )
        fig.supxlabel("Classification threshold")
        fig.supylabel(ylabel)
        fig.tight_layout(rect=(0.025, 0.025, 1, 0.93))
        fig.savefig(plots_dir / f"{filename}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    threshold_curves("event_f1", "Event-based F1", "threshold_event_f1")
    threshold_curves(
        "false_alarms_per_day",
        "False alarms/day",
        "threshold_false_alarms",
        is_score=False,
    )

    # Approximate number of model evaluations relative to stride 10.
    # This is not measured GPU runtime, FLOPs or memory consumption.
    for metric, ylabel, filename in [
        ("event_f1", "Event-based F1", "cost_vs_event_f1"),
        ("sample_f1", "Sample-based F1", "cost_vs_sample_f1"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for method in methods:
            subset = best[best["method"] == method].sort_values(
                "stride", ascending=False
            )
            ax.plot(
                10 / subset["stride"],
                subset[metric],
                "o-",
                color=colors[method],
                label=METHODS[method],
                alpha=0.85,
            )
        # The black rings identify the event-F1-selected winner at each stride.
        ax.scatter(
            10 / best_stride["stride"],
            best_stride[metric],
            facecolors="none",
            edgecolors="black",
            s=110,
            linewidths=1.2,
            label="Best event F1 per stride",
            zorder=5,
        )
        original = df[
            (df["method"] == "baseline")
            & (df["stride"] == 10)
            & np.isclose(df["threshold"], 0.5, rtol=0, atol=1e-12)
        ]
        if not original.empty:
            ax.scatter(
                [1],
                [original.iloc[0][metric]],
                marker="*",
                color="black",
                s=140,
                label="Original baseline (threshold 0.5)",
                zorder=6,
            )
        ax.set_xlabel("Relative number of model evaluations (10 / stride)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)
        ax.set_title("Performance versus approximate inference cost")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
        save(fig, filename)

    # Detection versus false alarms at the selected thresholds.
    fig, ax = plt.subplots(figsize=(10, 6))
    for method in methods:
        subset = best[best["method"] == method]
        ax.scatter(
            subset["false_alarms_per_day"],
            subset["event_sensitivity"],
            color=colors[method],
            label=METHODS[method],
            s=45,
        )
    # Several methods can occupy exactly the same point; label its stride once.
    for (x, y), group in best_stride.groupby(
        ["false_alarms_per_day", "event_sensitivity"]
    ):
        ax.scatter(x, y, facecolors="none", edgecolors="black", s=110, zorder=5)
        label = ", ".join(f"{s:g}s" for s in sorted(group["stride"]))
        ax.annotate(
            label, (x, y), xytext=(5, 6), textcoords="offset points", fontsize=9
        )
    ax.set_xscale("symlog", linthresh=1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("False alarms per day")
    ax.set_ylabel("Event sensitivity")
    ax.set_title("Detection–false alarm trade-off at selected thresholds")
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "sensitivity_vs_false_alarms")

    print("\n=== Best configuration per stride ===")
    print(best_stride.sort_values("stride").to_string(index=False))
    print(f"\nPlots saved to: {plots_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    plot_multistride_evaluation(args.results_dir)
