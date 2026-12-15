import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Relative locations of official evaluation results within each training run
DATASETS = {
    "CHB-MIT validation": "validation_official_evaluation",
    "CHB-MIT test": "test_official_evaluation",
    "Siena": "cross_dataset/siena_official_evaluation",
    "SeizeIT": "cross_dataset/seizeit_official_evaluation",
    "TUH": "cross_dataset/tuh_official_evaluation",
}

RUN_LABELS = {
    "chbmit_run01": "Run 01 - Baseline",
    "chbmit_run02": "Run 02 - Oversampling",
    "chbmit_run03": "Run 03 - Augmentation",
    "chbmit_run04": "Run 04 - Reproduction",
}

CONFIGURATIONS = {
    "original_baseline": "Original baseline",
    "optimised_baseline": "Optimised baseline",
    "optimised_centre": "Optimised centre",
    "optimised_mean": "Optimised mean",
}

METRICS = {
    "sample_sensitivity": "Sample sensitivity",
    "sample_precision": "Sample precision",
    "sample_f1": "Sample F1",
    "event_sensitivity": "Event sensitivity",
    "event_precision": "Event precision",
    "event_f1": "Event F1",
    "false_alarms_per_day": "False alarms per day",
    "false_positive_seconds_per_day": "False-positive seconds per day",
}


def load_official_results(directory):
    """Locate and validate the official evaluation summary for a dataset."""

    if not directory.is_dir():
        return None

    required = {"configuration", "method", "stride", "threshold", *METRICS.keys()}
    candidates = []

    # Identify the summary CSV by its columns and configuration entries
    # rather than relying on a specific filename
    for path in sorted(directory.glob("*.csv")):
        df = pd.read_csv(path)

        if not required.issubset(df.columns):
            continue
        if set(df["configuration"]) != set(CONFIGURATIONS):
            continue
        if not df["configuration"].is_unique:
            continue

        candidates.append((path, df))

    # Require exactly one valid summary to avoid ambiguous comparisons
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one official summary CSV in {directory}, found {len(candidates)}"
        )
    path, df = candidates[0]
    print("Loaded:", path)

    return df


def main():
    """Compare official SzCORE evaluation metrics across training runs."""

    parser = argparse.ArgumentParser(
        description="Compare official SzCORE results across runs."
    )
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames = []

    # Collect official evaluation results for every run and dataset
    for run_dir in args.runs:
        for dataset, relative_path in DATASETS.items():
            df = load_official_results(run_dir / relative_path)

            if df is None:
                print(f"Pending: {run_dir.name} / {dataset}")
                continue
            df = df.copy()
            df["run"] = run_dir.name
            df["dataset"] = dataset

            frames.append(df)

    if not frames:
        raise RuntimeError("No official results found.")

    # Consolidate all available evaluation results into a single table
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(args.output_dir / "combined_official_metrics.csv", index=False)
    datasets = list(DATASETS)
    runs = [path.name for path in args.runs]

    # plotting choices
    x = np.arange(len(datasets))
    width = 0.8 / len(runs)

    # Generate one figure per metric, with one subplot for each inference
    # configuration and a shared vertical scale for direct comparison
    for metric, ylabel in METRICS.items():
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
        for ax, (config, title) in zip(
            axes.flat,
            CONFIGURATIONS.items(),
        ):
            for i, run in enumerate(runs):
                subset = combined[
                    (combined["run"] == run) & (combined["configuration"] == config)
                ]

                # Maintain a consistent dataset order across runs,
                # representing missing evaluations as NaN
                values = (
                    subset.set_index("dataset")[metric]
                    .reindex(datasets)
                    .to_numpy(dtype=float)
                )

                # Centre the group of training run bars around each dataset
                offset = (i - (len(runs) - 1) / 2) * width
                ax.bar(x + offset, values, width=width, label=RUN_LABELS.get(run, run))

            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xticks(x)
            ax.set_xticklabels(datasets, rotation=25, ha="right")
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)

            # False-positive rates are not bounded between zero and one
            if metric not in {"false_alarms_per_day", "false_positive_seconds_per_day"}:
                ax.set_ylim(0, 1)
            else:
                ax.set_ylim(bottom=0)

        # Use a single legend shared across all four configuration subplots
        handles, labels = axes[0, 0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=len(runs),
        )
        fig.suptitle(f"{ylabel} across training runs", fontsize=15)
        fig.tight_layout(rect=[0, 0, 1, 0.88])
        fig.savefig(
            args.output_dir / f"comparison_{metric}.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

    # Summarise evaluation coverage: each completed run-dataset combination
    # should contain four inference configurations
    print("\n=== Available official evaluations ===")
    print(combined.groupby(["run", "dataset"]).size().unstack(fill_value=0))
    print("\nResults saved to:", args.output_dir)
    print("PASS: Official comparison completed.")


if __name__ == "__main__":
    main()
