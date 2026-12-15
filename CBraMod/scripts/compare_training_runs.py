import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    """Compare training dynamics and selected checkpoints across CBraMod runs."""
    parser = argparse.ArgumentParser(description="Compare CBraMod training runs.")
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_labels = {
        "chbmit_run01": "Run 01 - Baseline",
        "chbmit_run02": "Run 02 - Oversampling",
        "chbmit_run03": "Run 03 - Temporal augmentation",
        "chbmit_run04": "Run 04 - Original reproduction",
    }

    runs = {}
    best_epochs = {}
    summaries = []

    # Load epoch-level training and validation metrics for each run
    for run_dir in args.runs:
        metrics_path = run_dir / "training_metrics.csv"
        df = pd.read_csv(metrics_path)
        df = df.sort_values("epoch").reset_index(drop=True)
        label = run_labels.get(run_dir.name, run_dir.name)
        runs[label] = df

        # Select the epoch with the highest validation ROC-AUC,
        # matching the checkpoint selection criterion used during training
        best = df.loc[df["roc_auc"].idxmax()].copy()
        best_epochs[label] = int(best["epoch"])
        best["run"] = run_dir.name
        best["label"] = label

        # Calculate the cumulative training time across all epochs in hours
        best["total_training_hours"] = df["time_minutes"].sum() / 60
        summaries.append(best)

    metrics = {
        "training_loss": "Training loss",
        "roc_auc": "Validation ROC-AUC",
        "pr_auc": "Validation PR-AUC",
        "balanced_accuracy": "Validation balanced accuracy",
        "sensitivity": "Validation sensitivity",
        "specificity": "Validation specificity",
        "precision": "Validation precision",
        "f1_score": "Validation F1 score",
    }

    # Compare the evolution of training and validation metrics across epochs
    for metric, ylabel in metrics.items():
        fig, ax = plt.subplots(figsize=(9, 5))

        for label, df in runs.items():
            (line,) = ax.plot(df["epoch"], df[metric], label=label, linewidth=1.8)

            # Highlight the selected checkpoint on every metric curve.
            # The selected epoch maximises ROC-AUC, not necessarily this metric.
            best_epoch = best_epochs[label]
            selected = df.loc[df["epoch"] == best_epoch].iloc[0]
            ax.scatter(
                selected["epoch"],
                selected[metric],
                color=line.get_color(),
                edgecolor="black",
                s=65,
                zorder=5,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " across training runs")
        ax.grid(alpha=0.25)
        ax.legend()
        ax.set_xlim(left=1)
        fig.tight_layout()
        fig.savefig(
            args.output_dir / f"comparison_{metric}.png", dpi=300, bbox_inches="tight"
        )

        plt.close(fig)

    # Consolidate the metrics at the selected epoch of each training run
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.output_dir / "selected_epochs_comparison.csv", index=False)

    columns = [
        "run",
        "epoch",
        "training_loss",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "sensitivity",
        "specificity",
        "precision",
        "f1_score",
        "total_training_hours",
    ]

    print("\n=== Selected epoch comparison ===")
    print(summary[columns].to_string(index=False))
    print("\nResults saved to:", args.output_dir)
    print("PASS: Training comparison completed.")


if __name__ == "__main__":
    main()
