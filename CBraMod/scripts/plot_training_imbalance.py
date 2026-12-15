"""Visualise class imbalance and compare CBraMod training sampling strategies."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Class distribution of the adapted CHB-MIT training dataset
ORIGINAL_POSITIVE = 1163
ORIGINAL_NEGATIVE = 314343
ADDITIONAL_POSITIVE = 1895

BATCH_SIZE = 64
OVERSAMPLING_FRACTION = 0.05

# Number of seizure windows per training patient before augmentation
ORIGINAL_PER_PATIENT = np.array(
    [
        74,
        20,
        45,
        42,
        62,
        24,
        36,
        97,
        31,
        49,
        83,
        184,
        67,
        24,
        214,
        14,
        32,
        38,
        27,
    ]
)

# Number of additional seizure windows generated through augmentation
# for each training patient, verified against the generated files on HaaS
AUGMENTED_PER_PATIENT = np.array(
    [
        133,
        36,
        77,
        67,
        92,
        32,
        67,
        168,
        35,
        80,
        163,
        276,
        99,
        36,
        355,
        21,
        52,
        57,
        49,
    ]
)

COLOURS = {
    "background": "#4C78A8",
    "seizure": "#F58518",
    "augmented": "#54A24B",
}

RUN_COLOURS = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
]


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


def plot_class_distribution(output_dir):
    """Compare the training class distribution before and after augmentation."""
    fig, ax = plt.subplots(figsize=(8, 5))

    labels = ["Original dataset", "Augmented dataset"]

    # Augmentation adds seizure windows without modifying the background class
    background = [ORIGINAL_NEGATIVE, ORIGINAL_NEGATIVE]
    seizure = [ORIGINAL_POSITIVE, ORIGINAL_POSITIVE + ADDITIONAL_POSITIVE]
    x = np.arange(len(labels))
    width = 0.3
    bars1 = ax.bar(
        x - width / 2,
        background,
        width,
        label="Background",
        color=COLOURS["background"],
    )

    bars2 = ax.bar(
        x + width / 2, seizure, width, label="Seizure", color=COLOURS["seizure"]
    )

    for bars in [bars1, bars2]:
        ax.bar_label(
            bars, labels=[f"{int(bar.get_height()):,}" for bar in bars], padding=4
        )

    # Use a logarithmic scale to visualise the severe class imbalance
    ax.set_yscale("log")
    ax.set_ylim(500, 1000000)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of windows — log scale")
    ax.set_title("Training dataset class imbalance", fontweight="bold")
    ax.legend(frameon=False)
    format_axis(ax)
    save_figure(fig, output_dir, "training_class_distribution.png")


def plot_patient_distribution(output_dir):
    """Visualise the contribution of each training patient to augmentation."""
    patients = [f"{i:02d}" for i in range(1, 20)]
    fig, ax = plt.subplots(figsize=(12, 5))

    # Stack additional seizure windows above the original windows
    # to show their contribution to each patient's training data
    ax.bar(
        patients,
        ORIGINAL_PER_PATIENT,
        label="Original seizure windows",
        color=COLOURS["seizure"],
    )
    ax.bar(
        patients,
        AUGMENTED_PER_PATIENT,
        bottom=ORIGINAL_PER_PATIENT,
        label="Additional seizure windows",
        color=COLOURS["augmented"],
    )

    ax.set_xlabel("Training patient")
    ax.set_ylabel("Number of seizure windows")
    ax.set_title(
        "Distribution of seizure windows across training patients", fontweight="bold"
    )
    ax.legend(frameon=False)
    format_axis(ax)
    save_figure(fig, output_dir, "training_seizure_windows_per_patient.png")

    # Save patient-specific statistics for local diagnostic analysis
    pd.DataFrame(
        {
            "patient": patients,
            "original_seizure_windows": ORIGINAL_PER_PATIENT,
            "additional_seizure_windows": AUGMENTED_PER_PATIENT,
            "total_seizure_windows": (ORIGINAL_PER_PATIENT + AUGMENTED_PER_PATIENT),
        }
    ).to_csv(output_dir / "training_seizure_windows_per_patient.csv", index=False)


def calculate_sampling_statistics():
    """
    Calculate theoretical sampling statistics for the three adapted
    CBraMod training strategies.

    Returns
    -------
    pd.DataFrame
        Training dataset sizes, positive sampling fractions, expected
        seizure samples per epoch and batch, and probabilities of
        background-only batches.
    """
    original_total = ORIGINAL_POSITIVE + ORIGINAL_NEGATIVE
    augmented_total = original_total + ADDITIONAL_POSITIVE

    # Effective positive sampling fraction for each training strategy:
    # original distribution, weighted oversampling and augmented distribution
    fractions = np.array(
        [
            ORIGINAL_POSITIVE / original_total,
            OVERSAMPLING_FRACTION,
            (ORIGINAL_POSITIVE + ADDITIONAL_POSITIVE) / augmented_total,
        ]
    )

    # Oversampling changes the sampling probabilities without increasing
    # the number of draws per epoch, whereas augmentation adds new windows
    samples_per_epoch = np.array([original_total, original_total, augmented_total])

    # Expected counts follow from the positive sampling fraction.
    # The background-only batch probability assumes independent sampling
    # with a constant positive probability and a full batch of 64 samples.
    return pd.DataFrame(
        {
            "run": [
                "Run 01",
                "Run 02",
                "Run 03",
            ],
            "strategy": [
                "Original",
                "Oversampling",
                "Augmentation",
            ],
            "samples_per_epoch": samples_per_epoch,
            "positive_fraction": fractions,
            "expected_positive_per_epoch": (samples_per_epoch * fractions),
            "expected_positive_per_batch": (BATCH_SIZE * fractions),
            "background_only_batch_probability": ((1 - fractions) ** BATCH_SIZE),
            "batches_per_epoch": np.ceil(samples_per_epoch / BATCH_SIZE).astype(int),
        }
    )


def plot_sampling_comparison(results, output_dir):
    """Compare the expected sampling behaviour of the training strategies."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    labels = [
        f"{run}\n{strategy}"
        for run, strategy in zip(results["run"], results["strategy"])
    ]

    # Define the metric, title, axis label, scaling and numerical format
    # for each subplot
    metrics = [
        (
            "expected_positive_per_epoch",
            "Seizure samples per epoch",
            "Expected number",
            1,
            "%.0f",
        ),
        (
            "expected_positive_per_batch",
            "Seizure samples per batch",
            "Expected number",
            1,
            "%.2f",
        ),
        (
            "background_only_batch_probability",
            "Background-only batches",
            "Probability (%)",
            100,
            "%.1f",
        ),
    ]

    for ax, metric in zip(axes, metrics):
        column, title, ylabel, scale, fmt = metric
        values = results[column] * scale
        bars = ax.bar(labels, values, color=RUN_COLOURS)
        ax.bar_label(bars, fmt=fmt, padding=4)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 100 if scale == 100 else values.max() * 1.2)
        format_axis(ax)

    fig.suptitle("Comparison of training sampling strategies", fontweight="bold")

    save_figure(fig, output_dir, "training_sampling_comparison.png")


def main(output_dir):
    """Generate training imbalance figures and save sampling statistics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Verify consistency between patient-level counts and dataset totals
    assert ORIGINAL_PER_PATIENT.sum() == ORIGINAL_POSITIVE
    assert AUGMENTED_PER_PATIENT.sum() == ADDITIONAL_POSITIVE

    plot_class_distribution(output_dir)
    plot_patient_distribution(output_dir)
    results = calculate_sampling_statistics()
    plot_sampling_comparison(results, output_dir)
    results.to_csv(output_dir / "training_sampling_statistics.csv", index=False)

    print("\n=== Sampling statistics ===")
    print(results.to_string(index=False))
    print("\nPASS: Training imbalance plots generated.")


# Entry point for command-line execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    main(args.output_dir)
