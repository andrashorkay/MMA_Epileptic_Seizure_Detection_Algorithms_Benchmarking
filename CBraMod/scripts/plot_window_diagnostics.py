"""Generate cross-dataset window-level and patient-level diagnostic figures."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Dataset identifiers and corresponding display names
DATASETS = {
    "chbmit": "CHB-MIT test",
    "siena": "Siena",
    "seizeit": "SeizeIT",
    "tuh": "TUH",
}

# Consistent dataset colours across all figures
COLOURS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#B279A2",
]


def load_results(input_dir):
    """Load pooled window-level and individual patient-level metrics.
    pooled means we combine all windows across patients to compute a single metric for the dataset.
    patient means we compute metrics for each patient individually."""
    pooled_results = []
    patient_results = {}

    for name, label in DATASETS.items():
        pooled = pd.read_csv(input_dir / f"{name}_window_metrics.csv")
        patients = pd.read_csv(input_dir / f"{name}_patient_metrics.csv")

        if len(pooled) != 1:
            raise ValueError(f"Expected one pooled result for {name}")

        pooled["dataset"] = label
        pooled_results.append(pooled)
        patient_results[name] = patients

    return (pd.concat(pooled_results, ignore_index=True), patient_results)


def format_axis(ax):
    """Apply consistent formatting to plot axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def save_figure(fig, output_dir, filename):
    """Save a high-resolution figure and release its resources."""
    path = output_dir / filename

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path}")


def plot_window_auc(results, output_dir):
    """Compare pooled window-level ROC-AUC and PR-AUC across datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric, title in zip(axes, ["ROC_AUC", "PR_AUC"], ["ROC-AUC", "PR-AUC"]):
        values = 100 * results[metric]
        bars = ax.bar(results["dataset"], values, color=COLOURS)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_title(title)
        ax.set_ylabel(f"{title} (%)")
        ax.set_ylim(0, 110)

        # Random ranking corresponds to a ROC-AUC of 0.5
        if metric == "ROC_AUC":
            ax.axhline(
                50, color="black", linestyle="--", linewidth=1, label="Random ranking"
            )
            ax.legend(frameon=False)

        format_axis(ax)
    fig.suptitle("Cross-dataset window-level discrimination", fontweight="bold")
    save_figure(fig, output_dir, "cross_dataset_window_auc.png")


def plot_prevalence(results, output_dir):
    """Compare the proportion of seizure windows across datasets."""
    fig, ax = plt.subplots(figsize=(8, 5))
    prevalence = 100 * results["prevalence"]
    bars = ax.bar(results["dataset"], prevalence, color=COLOURS)
    ax.bar_label(bars, fmt="%.3f%%", padding=4)

    # Use a logarithmic scale because seizure prevalence varies
    # substantially between datasets
    ax.set_yscale("log")
    ax.set_ylim(prevalence.min() / 2, prevalence.max() * 2)
    ax.set_ylabel("Seizure windows (%) — log scale")
    ax.set_title("Seizure prevalence across datasets", fontweight="bold")
    format_axis(ax)
    save_figure(fig, output_dir, "cross_dataset_seizure_prevalence.png")


def plot_pr_auc_vs_prevalence(results, output_dir):
    """Compare model PR-AUC with the corresponding chance reference."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(results))
    width = 0.35
    pr_auc = 100 * results["PR_AUC"]
    prevalence = 100 * results["prevalence"]

    # Seizure prevalence provides a chance-level reference for
    # interpreting PR-AUC under different levels of class imbalance
    bars1 = ax.bar(x - width / 2, pr_auc, width, label="Model PR-AUC", color="#4C78A8")
    bars2 = ax.bar(
        x + width / 2,
        prevalence,
        width,
        label="Seizure prevalence (chance reference)",
        color="#AAAAAA",
    )

    ax.bar_label(bars1, fmt="%.2f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(results["dataset"])
    ax.set_ylabel("Percentage (%)")
    ax.set_title("PR-AUC relative to seizure prevalence", fontweight="bold")
    ax.set_ylim(0, max(pr_auc.max(), prevalence.max()) * 1.2)
    ax.legend(frameon=False)
    format_axis(ax)
    save_figure(fig, output_dir, "cross_dataset_pr_auc_vs_prevalence.png")


def plot_patient_auc(patient_results, output_dir):
    """Visualise the distribution of patient-level ROC-AUC and PR-AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # Fix the random seed to make scatter point placement reproducible
    rng = np.random.default_rng(3407)

    for ax, metric, title in zip(
        axes, ["ROC_AUC", "PR_AUC"], ["Patient-level ROC-AUC", "Patient-level PR-AUC"]
    ):
        distributions = []
        labels = []

        for name, label in DATASETS.items():
            # Exclude patients for whom the corresponding AUC is undefined
            values = patient_results[name][metric].dropna().to_numpy() * 100

            distributions.append(values)
            labels.append(f"{label}\n(n={len(values)})")

        boxplot = ax.boxplot(
            distributions,
            patch_artist=True,
            showfliers=False,
            showmeans=True,
            widths=0.5,
            meanprops={
                "marker": "D",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markersize": 5,
            },
            medianprops={
                "color": "black",
                "linewidth": 1.5,
            },
        )

        for patch, colour in zip(boxplot["boxes"], COLOURS):
            patch.set_facecolor(colour)
            patch.set_alpha(0.45)

        # Display all valid individual patient scores, including outliers.
        # Horizontal jitter reduces overlap between points.
        for i, values in enumerate(distributions, start=1):
            jitter = rng.uniform(-0.12, 0.12, len(values))

            ax.scatter(
                i + jitter, values, color=COLOURS[i - 1], alpha=0.35, s=10, zorder=3
            )

        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        ax.set_ylabel("AUC (%)")
        ax.set_title(title)
        ax.set_ylim(0, 105)

        if metric == "ROC_AUC":
            ax.axhline(50, color="black", linestyle="--", linewidth=1)

        format_axis(ax)

    fig.suptitle("Distribution of patient-level discrimination", fontweight="bold")
    save_figure(fig, output_dir, "cross_dataset_patient_auc.png")


def plot_false_positives(patients, dataset_name, output_dir, top_n=10):
    """Identify patients contributing the largest numbers of false positives."""
    total_fp = patients["FP"].sum()

    if total_fp == 0:
        print(f"No false positives for {dataset_name}")
        return

    # Rank patients by their absolute number of false-positive windows
    top_patients = (
        patients[patients["FP"] > 0]
        .nlargest(top_n, "FP")
        .sort_values("FP", ascending=True)
    )

    # Quantify how strongly false positives are concentrated among patients
    percentage = 100 * top_patients["FP"].sum() / total_fp

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(top_patients["patient"], top_patients["FP"], color="#4C78A8")
    ax.bar_label(bars, fmt="%d", padding=4)
    ax.set_xlabel("False-positive ten-second windows")
    ax.set_title(
        f"{DATASETS[dataset_name]}: "
        f"patients with most false positives\n"
        f"Top {len(top_patients)} patients account for "
        f"{percentage:.1f}% of all false positives",
        fontweight="bold",
    )
    ax.set_xlim(0, top_patients["FP"].max() * 1.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    save_figure(fig, output_dir, f"{dataset_name}_false_positives_per_patient.png")


def main(input_dir, output_dir):
    """Generate all diagnostic figures and save consolidated window metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    results, patient_results = load_results(input_dir)

    plot_window_auc(results, output_dir)
    plot_prevalence(results, output_dir)
    plot_pr_auc_vs_prevalence(results, output_dir)
    plot_patient_auc(patient_results, output_dir)

    # Examine the concentration of false positives in the larger datasets
    # with patient-specific figures intended for local diagnostic use
    for name in ["seizeit", "tuh"]:
        plot_false_positives(patient_results[name], name, output_dir)

    results.to_csv(output_dir / "combined_window_metrics.csv", index=False)
    print("\nPASS: Window diagnostic plots generated.")


# Entry point for command-line execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)
