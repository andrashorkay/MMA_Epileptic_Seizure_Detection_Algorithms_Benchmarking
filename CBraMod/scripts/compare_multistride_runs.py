import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = {
    "event_f1": "Event F1",
    "sample_f1": "Sample F1",
    "false_alarms_per_day": "False alarms per day",
    "false_positive_seconds_per_day": "False positive seconds per day",
}


def compare_runs(run_dirs, output_dir):
    """
    Compare multistride validation results across training runs relative
    to their respective original baseline configurations.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    stride_results = []
    method_results = []
    stride_method_results = []

    for run_dir in run_dirs:
        root = run_dir / "validation_multistride_fine"
        metrics = pd.read_csv(root / "dataset_metrics.csv")

        # Identify the original non-overlapping baseline for each run:
        # 10-second stride and classification threshold of 0.5
        baseline = metrics[
            (metrics["stride"] == 10)
            & (metrics["method"] == "baseline")
            & np.isclose(metrics["threshold"], 0.5, rtol=0, atol=1e-12)
        ]

        if len(baseline) != 1:
            raise ValueError(f"Invalid baseline for {run_dir.name}")
        baseline = baseline.iloc[0]

        # Load the best validation configurations grouped by stride,
        # aggregation method and stride-method combination
        for filename, collection in [
            ("best_per_stride.csv", stride_results),
            ("best_per_method.csv", method_results),
            ("best_per_stride_method.csv", stride_method_results),
        ]:
            df = pd.read_csv(root / filename)

            df["run"] = run_dir.name

            # Calculate absolute changes relative to the same run's baseline,
            # rather than comparing against a common baseline across runs
            for metric in METRICS:
                df[f"baseline_{metric}"] = baseline[metric]
                df[f"delta_{metric}"] = df[metric] - baseline[metric]

            collection.append(df)

        print(f"Loaded: {run_dir.name}")

    # Consolidate validation results across all training runs
    stride_df = pd.concat(stride_results, ignore_index=True)
    method_df = pd.concat(method_results, ignore_index=True)
    stride_method_df = pd.concat(stride_method_results, ignore_index=True)
    stride_df.to_csv(output_dir / "combined_best_per_stride.csv", index=False)
    method_df.to_csv(output_dir / "combined_best_per_method.csv", index=False)
    stride_method_df.to_csv(
        output_dir / "combined_best_per_stride_method.csv", index=False
    )

    # Compare changes relative to each run's original baseline.
    # Each stride is represented by its best aggregation method and threshold,
    # selected according to validation event F1 and false alarm rate.
    for metric, label in METRICS.items():
        fig, ax = plt.subplots(figsize=(8, 5))

        for run, group in stride_df.groupby("run", sort=False):
            group = group.sort_values("stride")

            ax.plot(
                group["stride"],
                group[f"delta_{metric}"],
                marker="o",
                label=run.replace("chbmit_run", "Run "),
            )

        # Zero indicates unchanged performance relative to the baseline
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Sliding-window stride (s)")
        ax.set_ylabel(f"Change in {label}")
        ax.set_title(f"Validation performance: {label}")
        ax.set_xticks(sorted(stride_df["stride"].unique()))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            output_dir / f"comparison_stride_{metric}.png",
            dpi=300,
        )
        plt.close(fig)

    # Compare the best configuration for each aggregation method.
    # The optimal stride and threshold may differ between methods and runs.
    methods = ["baseline", "last", "centre", "mean", "maximum"]
    pivot = method_df.pivot(
        index="method",
        columns="run",
        values="delta_event_f1",
    ).reindex(methods)

    pivot.columns = [name.replace("chbmit_run", "Run ") for name in pivot.columns]

    ax = pivot.plot.bar(figsize=(10, 5))
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Aggregation method")
    ax.set_ylabel("Change in event F1")
    ax.set_title("Validation performance by aggregation method")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(
        output_dir / "comparison_aggregation_event_f1.png",
        dpi=300,
    )
    plt.close(fig)
    print("\n=== Best configurations per stride ===")

    # Display both absolute performance metrics and changes from the baseline
    columns = [
        "run",
        "stride",
        "method",
        "threshold",
        "event_f1",
        "delta_event_f1",
        "sample_f1",
        "delta_sample_f1",
        "false_alarms_per_day",
        "delta_false_alarms_per_day",
    ]

    print(stride_df[columns].round(6).to_string(index=False))
    print(f"\nResults saved to: {output_dir}")
    print("PASS: Multistride comparison completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare multistride validation results across runs."
    )
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    compare_runs(args.runs, args.output_dir)
