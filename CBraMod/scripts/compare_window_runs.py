import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATASETS = {"chbmit": "CHB-MIT", "siena": "Siena", "seizeit": "SeizeIT", "tuh": "TUH"}

RUN_LABELS = {
    "chbmit_run01": "Run 01 - Baseline",
    "chbmit_run02": "Run 02 - Oversampling",
    "chbmit_run03": "Run 03 - Augmentation",
    "chbmit_run04": "Run 04 - Reproduction",
}

# Metrics calculated by pooling all windows within each dataset
WINDOW_METRICS = {
    "ROC_AUC": "Pooled ROC-AUC",
    "PR_AUC": "Pooled PR-AUC",
    "sensitivity": "Window sensitivity",
    "specificity": "Window specificity",
    "precision": "Window precision",
    "F1": "Window F1",
    "FP_windows_per_hour": "False-positive windows per hour",
}

# Metrics averaged across individual patients
PATIENT_METRICS = {
    "mean_patient_ROC_AUC": "Mean patient ROC-AUC",
    "mean_patient_PR_AUC": "Mean patient PR-AUC",
}


def find_metrics_file(root, filename):
    """Locate a unique metrics file within the diagnostic directory."""

    # Search recursively to accommodate different result directory structures
    matches = sorted(root.rglob(filename))

    if not matches:
        return None
    if len(matches) != 1:
        raise RuntimeError(f"Multiple files found for {filename}: {matches}")

    return matches[0]


def plot_metrics(df, metrics, runs, output_dir):
    """Generate grouped bar charts comparing metrics across training runs."""

    datasets = list(DATASETS)
    x = np.arange(len(datasets))
    width = 0.8 / len(runs)

    for metric, ylabel in metrics.items():
        fig, ax = plt.subplots(figsize=(10, 5))

        for i, run in enumerate(runs):
            subset = df[df["run"] == run]

            # Maintain a consistent dataset order, with missing results
            # represented by NaN rather than zero
            values = (
                subset.set_index("dataset")[metric]
                .reindex(datasets)
                .to_numpy(dtype=float)
            )

            # Centre the group of training run bars around each dataset
            offset = (i - (len(runs) - 1) / 2) * width
            ax.bar(x + offset, values, width=width, label=RUN_LABELS.get(run, run))

        ax.set_xticks(x)
        ax.set_xticklabels(DATASETS.values())
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " across training runs")

        # False-positive window rates are not bounded between zero and one
        if metric == "FP_windows_per_hour":
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(0, 1)

        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            output_dir / f"comparison_{metric}.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)


def main():
    """Consolidate and compare window-level and patient-level results across runs."""

    parser = argparse.ArgumentParser(
        description="Compare window and patient metrics across runs."
    )

    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    window_frames = []
    patient_frames = []
    patient_summaries = []

    # Collect evaluation results for each training run and dataset
    for run_dir in args.runs:
        root = run_dir / "diagnostics" / "window_comparison"

        for dataset in DATASETS:
            window_path = find_metrics_file(root, f"{dataset}_window_metrics.csv")
            patient_path = find_metrics_file(root, f"{dataset}_patient_metrics.csv")

            # Allow comparisons before all dataset evaluations are completed
            if window_path is None:
                print(f"Pending: {run_dir.name} / {dataset}")
                continue

            window_df = pd.read_csv(window_path)

            if len(window_df) != 1:
                raise RuntimeError(f"Expected one summary row: {window_path}")

            window_df["run"] = run_dir.name
            window_df["dataset"] = dataset
            window_frames.append(window_df)
            print("Loaded:", window_path)
            if patient_path is None:
                print(f"Patient metrics missing: {run_dir.name} / {dataset}")
                continue

            patient_df = pd.read_csv(patient_path)

            patient_df["run"] = run_dir.name
            patient_df["dataset"] = dataset

            patient_frames.append(patient_df)

            # Convert undefined or non-numeric AUC values to NaN
            roc = pd.to_numeric(patient_df["ROC_AUC"], errors="coerce")
            pr = pd.to_numeric(patient_df["PR_AUC"], errors="coerce")

            # Use the same subset of patients for both AUC summaries
            valid = roc.notna() & pr.notna()

            # Calculate macro-averaged AUC metrics and their variability
            # across patients, giving equal weight to each included patient
            patient_summaries.append(
                {
                    "run": run_dir.name,
                    "dataset": dataset,
                    "patients": len(patient_df),
                    "patients_with_valid_auc": valid.sum(),
                    "mean_patient_ROC_AUC": roc[valid].mean(),
                    "mean_patient_PR_AUC": pr[valid].mean(),
                    "std_patient_ROC_AUC": roc[valid].std(),
                    "std_patient_PR_AUC": pr[valid].std(),
                }
            )

    if not window_frames:
        raise RuntimeError("No window metrics found.")

    # Consolidate pooled window-level results across all runs and datasets
    windows = pd.concat(window_frames, ignore_index=True)
    windows.to_csv(args.output_dir / "combined_window_metrics.csv", index=False)

    runs = [path.name for path in args.runs]
    plot_metrics(windows, WINDOW_METRICS, runs, args.output_dir)
    print("\n=== Pooled window comparison ===")
    print(windows[["run", "dataset", *WINDOW_METRICS.keys()]].to_string(index=False))

    if patient_frames:
        # Retain individual patient metrics for local diagnostic analysis
        patients = pd.concat(patient_frames, ignore_index=True)
        patients.to_csv(args.output_dir / "combined_patient_metrics.csv", index=False)

        # Save dataset-level summaries of patient performance separately
        summary = pd.DataFrame(patient_summaries)
        summary.to_csv(args.output_dir / "patient_summary_comparison.csv", index=False)
        plot_metrics(summary, PATIENT_METRICS, runs, args.output_dir)

        print("\n=== Mean patient comparison ===")
        print(summary.to_string(index=False))

    print("\nResults saved to:", args.output_dir)
    print("PASS: Window comparison completed.")


if __name__ == "__main__":
    main()
