import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Inference configurations retained for official SzCORE evaluation
CONFIGURATIONS = [
    "original_baseline",
    "optimised_baseline",
    "optimised_centre",
    "optimised_mean",
]

LABELS = [
    "Original baseline",
    "Optimised baseline",
    "Optimised centre",
    "Optimised mean",
]

COLOURS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#B279A2",
]

METRICS = {
    "sample_f1": "Sample F1",
    "event_f1": "Event F1",
    "event_sensitivity": "Event sensitivity",
    "event_precision": "Event precision",
    "false_alarms_per_day": "False alarms per day",
}


def load_results(run_dir):
    """Load and combine official SzCORE evaluation results for a training run."""
    paths = {
        "CHB-MIT validation": run_dir
        / "validation_official_evaluation/official_metrics.csv",
        "CHB-MIT test": run_dir / "test_official_evaluation/official_metrics.csv",
        "Siena": run_dir
        / "cross_dataset/siena_official_evaluation/official_metrics.csv",
        "SeizeIT": run_dir
        / "cross_dataset/seizeit_official_evaluation/official_metrics.csv",
        "TUH": run_dir / "cross_dataset/tuh_official_evaluation/official_metrics.csv",
    }

    results = []

    for dataset, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        # Ensure that all four configurations are present exactly once
        if len(df) != len(CONFIGURATIONS) or set(df["configuration"]) != set(
            CONFIGURATIONS
        ):
            raise ValueError(f"Unexpected configurations in {path}")

        df["dataset"] = dataset
        results.append(df)

    return pd.concat(results, ignore_index=True)


def plot_metric(ax, results, datasets, metric):
    """Compare a selected evaluation metric across inference configurations."""
    x = np.arange(len(datasets))
    width = 0.19

    # Express bounded performance metrics as percentages while retaining
    # false alarm rates in their original units of alarms per day
    percentage = metric != "false_alarms_per_day"
    scale = 100 if percentage else 1

    for i, configuration in enumerate(CONFIGURATIONS):
        # Maintain a consistent dataset order for every configuration
        selected = (
            results[results["configuration"] == configuration]
            .set_index("dataset")
            .reindex(datasets)
        )

        values = selected[metric].to_numpy() * scale

        if not np.isfinite(values).all():
            raise ValueError(f"Missing or invalid values for {metric}")

        # Position the four configuration bars around each dataset centre
        bars = ax.bar(
            x + (i - 1.5) * width,
            values,
            width=width,
            label=LABELS[i],
            color=COLOURS[i],
        )

        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel(f"{METRICS[metric]} (%)" if percentage else METRICS[metric])

    ax.set_title(METRICS[metric], fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)

    # Use consistent limits for percentage metrics and adaptive limits
    # for false alarm rates
    if percentage:
        ax.set_ylim(top=110)
    else:
        ax.margins(y=0.15)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_comparison(results, datasets, metrics, title, output_path):
    """Generate and save a comparison figure containing one or more metrics."""
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(7 * n_metrics, 5.5), squeeze=False)
    axes = axes.ravel()

    for ax, metric in zip(axes, metrics):
        plot_metric(ax, results, datasets, metric)

    # Use a shared legend because all subplots contain the same configurations
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Reserve space for the shared legend and figure title
    fig.tight_layout(rect=[0, 0.12, 1, 0.92])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def main(run_dir):
    """Generate official SzCORE comparison figures for a single training run."""
    results = load_results(run_dir)
    output_dir = run_dir / "official_comparison_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_test = ["CHB-MIT validation", "CHB-MIT test"]

    # Compare held-out datasets without including the validation partition
    # used for inference configuration selection
    cross_dataset = ["CHB-MIT test", "Siena", "SeizeIT", "TUH"]

    # Validation versus test
    # Assess whether improvements obtained during validation transfer
    # to unseen CHB-MIT patients

    save_comparison(
        results,
        validation_test,
        ["sample_f1", "event_f1"],
        "CHB-MIT: validation versus test F1",
        output_dir / "validation_test_f1.png",
    )

    save_comparison(
        results,
        validation_test,
        ["event_sensitivity", "event_precision"],
        "CHB-MIT: validation versus test detection performance",
        output_dir / "validation_test_sensitivity_precision.png",
    )

    save_comparison(
        results,
        validation_test,
        ["false_alarms_per_day"],
        "CHB-MIT: validation versus test false alarms",
        output_dir / "validation_test_false_alarms.png",
    )

    # Cross-dataset comparison
    # Assess generalisation using the same frozen inference configurations
    # across the CHB-MIT test partition and external datasets

    save_comparison(
        results,
        cross_dataset,
        ["event_f1"],
        "Cross-dataset event F1",
        output_dir / "cross_dataset_event_f1.png",
    )

    save_comparison(
        results,
        cross_dataset,
        ["sample_f1"],
        "Cross-dataset sample F1",
        output_dir / "cross_dataset_sample_f1.png",
    )

    save_comparison(
        results,
        cross_dataset,
        ["event_sensitivity", "event_precision"],
        "Cross-dataset event detection performance",
        output_dir / "cross_dataset_sensitivity_precision.png",
    )

    save_comparison(
        results,
        cross_dataset,
        ["false_alarms_per_day"],
        "Cross-dataset false alarms",
        output_dir / "cross_dataset_false_alarms.png",
    )

    # Save consolidated numerical results
    results.to_csv(output_dir / "combined_official_metrics.csv", index=False)
    print("\nPASS: Official comparison plots generated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    main(args.run_dir)
