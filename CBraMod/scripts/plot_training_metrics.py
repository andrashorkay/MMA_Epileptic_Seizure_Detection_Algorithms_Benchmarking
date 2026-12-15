import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_training_metrics(results_dir):
    """
    Collective plotting of training metrics from a CBraMod training run.
    Generates plots for training loss, validation metrics, sensitivity/specificity,
    precision/F1-score, learning rate, and classification errors.
    Saves the plots in the 'plots' subdirectory of the results directory.
    """
    results_dir = Path(results_dir)
    df = pd.read_csv(results_dir / "training_metrics.csv")

    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    # best epoch is the one with the highest ROC-AUC score (as in original CBraMod training script)
    best_epoch = df.loc[df["roc_auc"].idxmax(), "epoch"]

    def plot_metrics(columns, labels, ylabel, title, filename, ylim=None):

        fig, ax = plt.subplots(figsize=(10, 5))
        for column, label in zip(columns, labels):
            ax.plot(df["epoch"], df[column], label=label, linewidth=1.5)

        ax.axvline(
            best_epoch,
            color="black",
            linestyle="--",
            alpha=0.6,
            label=f"Selected epoch ({best_epoch})",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(df["epoch"].min(), df["epoch"].max())
        if ylim is not None:
            ax.set_ylim(ylim)

        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / f"{filename}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Training loss
    plot_metrics(
        ["training_loss"],
        ["Training loss"],
        "Binary cross-entropy loss",
        "Training loss evolution",
        "training_loss",
    )

    # Main validation metrics
    plot_metrics(
        ["balanced_accuracy", "roc_auc", "pr_auc"],
        ["Balanced accuracy", "ROC-AUC", "PR-AUC"],
        "Score",
        "Validation performance",
        "validation_metrics",
        ylim=(0, 1),
    )

    # Sensitivity and specificity
    plot_metrics(
        ["sensitivity", "specificity"],
        ["Sensitivity", "Specificity"],
        "Score",
        "Validation sensitivity and specificity",
        "sensitivity_specificity",
        ylim=(0, 1.02),
    )

    # Precision and F1-score
    plot_metrics(
        ["precision", "f1_score"],
        ["Precision", "F1-score"],
        "Score",
        "Validation seizure classification",
        "precision_f1",
        ylim=(0, 1),
    )

    # Learning rate
    plot_metrics(
        ["learning_rate"],
        ["Learning rate"],
        "Learning rate",
        "Learning rate evolution",
        "learning_rate",
    )

    # False positives and false negatives
    plot_metrics(
        ["fp", "fn"],
        ["False positives", "False negatives"],
        "Number of windows",
        "Validation classification errors",
        "classification_errors",
    )

    print(f"Selected epoch: {best_epoch}")
    print(f"Plots saved to: {plots_dir}")


# Entry point for command-line execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()

    plot_training_metrics(args.results_dir)
