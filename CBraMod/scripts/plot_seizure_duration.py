from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.preprocess_szcore_one import load_seizures

RUN_DIR = Path("results/chbmit_run01")
DIAGNOSTICS_DIR = RUN_DIR / "diagnostics"
OUTPUT_DIR = DIAGNOSTICS_DIR / "seizure_duration"
WINDOW_SECONDS = 10
THRESHOLD = 0.5

# Group seizures by duration to investigate the effect of window length
DURATION_BINS = [0, 10, 30, 60, 120, np.inf]
DURATION_LABELS = ["0-10 s", "10-30 s", "30-60 s", "60-120 s", ">120 s"]


def analyse_tuh():
    """Compare seizure detection using non-overlapping and stride-1 windows on TUH."""
    predictions_dir = RUN_DIR / "cross_dataset/tuh_predictions"
    annotations_dir = Path("data/szcore_tuh_annotations")
    files = sorted(predictions_dir.rglob("*_eeg_stride-1_predictions.csv"))

    if not files:
        raise ValueError("No TUH predictions found.")

    results = []

    for i, path in enumerate(files, start=1):
        relative = path.relative_to(predictions_dir)

        # Locate the corresponding reference annotations
        annotation_path = (
            annotations_dir
            / relative.parent
            / path.name.replace(
                "_eeg_stride-1_predictions.csv",
                "_events.tsv",
            )
        )
        seizures = load_seizures(annotation_path)

        # Only recordings containing reference seizures are relevant here
        if not seizures:
            continue

        df = pd.read_csv(path)
        onsets = df["onset"].to_numpy()
        probabilities = df["seizure_probability"].to_numpy()

        for start, end in seizures:
            # Identify all windows overlapping the reference seizure and
            # the subset corresponding to the non-overlapping baseline
            overlapping = (onsets < end) & (onsets + WINDOW_SECONDS > start)
            baseline = overlapping & (onsets % WINDOW_SECONDS == 0)
            baseline_max = probabilities[baseline].max() if baseline.any() else np.nan
            sliding_max = (
                probabilities[overlapping].max() if overlapping.any() else np.nan
            )

            # A seizure is considered detected if at least one overlapping
            # window exceeds the threshold. Seizures without available
            # windows are counted as undetected.
            results.append(
                {
                    "dataset": "TUH",
                    "patient": relative.parts[0],
                    "recording": str(relative),
                    "onset": start,
                    "duration": end - start,
                    "baseline_max": baseline_max,
                    "sliding_max": sliding_max,
                    "baseline_detected": (baseline_max > THRESHOLD),
                    "sliding_detected": (sliding_max > THRESHOLD),
                    "available_windows": overlapping.sum(),
                }
            )

        if i % 500 == 0:
            print(
                f"Processed {i}/{len(files)} recordings",
                flush=True,
            )

    return pd.DataFrame(results)


def prepare_results():
    """Combine existing seizure duration analysis results with the TUH results."""
    existing = pd.read_csv(DIAGNOSTICS_DIR / "seizure_duration_analysis.csv")

    # Preserve the previous results and add TUH.
    existing = existing[existing["dataset"].str.lower() != "tuh"]

    tuh = analyse_tuh()
    combined = pd.concat([existing, tuh], ignore_index=True)

    # Assign each seizure to a duration group with right-inclusive boundaries
    combined["duration_group"] = pd.cut(
        combined["duration"],
        bins=DURATION_BINS,
        labels=DURATION_LABELS,
        include_lowest=True,
        right=True,
    )

    # Save individual seizure statistics for local diagnostic analysis
    combined.to_csv(OUTPUT_DIR / "combined_seizure_duration_analysis.csv", index=False)

    return combined


def plot_duration_distribution(results):
    """Visualise the distribution of annotated seizure durations across datasets."""
    datasets = results["dataset"].unique()

    distributions = [
        results.loc[
            results["dataset"] == dataset,
            "duration",
        ].to_numpy()
        for dataset in datasets
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.boxplot(distributions, showmeans=True, patch_artist=True)
    ax.set_xticks(np.arange(1, len(datasets) + 1))
    ax.set_xticklabels(
        [
            f"{dataset}\n(n={len(values)})"
            for dataset, values in zip(datasets, distributions)
        ]
    )

    # Use a logarithmic scale to accommodate the wide range of seizure durations
    ax.set_yscale("log")
    ax.set_ylabel("Seizure duration (s) — log scale")
    ax.set_title("Distribution of annotated seizure durations", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "seizure_duration_distribution.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_detection_by_duration(results):
    """Compare seizure detection rates across duration groups and window strides."""
    datasets = results["dataset"].unique()
    fig, axes = plt.subplots(
        len(datasets), 1, figsize=(11, 3.2 * len(datasets)), squeeze=False
    )

    summaries = []
    for ax, dataset in zip(axes.ravel(), datasets):
        selected = results[results["dataset"] == dataset]

        # Calculate detection rates within each duration group,
        # retaining groups without reference seizures
        grouped = (
            selected.groupby("duration_group", observed=False)
            .agg(
                seizures=("duration", "size"),
                baseline_rate=("baseline_detected", "mean"),
                sliding_rate=("sliding_detected", "mean"),
            )
            .reindex(DURATION_LABELS)
        )

        grouped["dataset"] = dataset
        summaries.append(grouped.reset_index())
        x = np.arange(len(DURATION_LABELS))
        width = 0.35
        ax.bar(
            x - width / 2,
            100 * grouped["baseline_rate"],
            width,
            label="Non-overlapping baseline",
            color="#4C78A8",
        )
        ax.bar(
            x + width / 2,
            100 * grouped["sliding_rate"],
            width,
            label="Stride-1 sliding windows",
            color="#F58518",
        )

        # Include the number of reference seizures in each duration group
        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                f"{label}\n(n={int(count)})"
                for label, count in zip(
                    DURATION_LABELS,
                    grouped["seizures"],
                )
            ]
        )

        ax.set_ylim(0, 105)
        ax.set_ylabel("Detected seizures (%)")
        ax.set_title(dataset)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right")

    fig.suptitle("Seizure detection rate versus duration", fontweight="bold")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "seizure_detection_vs_duration.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)
    pd.concat(summaries, ignore_index=True).to_csv(
        OUTPUT_DIR / "detection_by_duration_group.csv", index=False
    )


def main():
    """Generate seizure duration diagnostics and dataset-level summaries."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = prepare_results()
    plot_duration_distribution(results)
    plot_detection_by_duration(results)

    # Aggregate individual seizure results across each dataset.
    # Also count seizures for which no overlapping prediction window exists.
    summary = results.groupby("dataset").agg(
        seizures=("duration", "size"),
        median_duration=("duration", "median"),
        baseline_detected=("baseline_detected", "sum"),
        sliding_detected=("sliding_detected", "sum"),
        baseline_rate=("baseline_detected", "mean"),
        sliding_rate=("sliding_detected", "mean"),
        no_available_windows=(
            "available_windows",
            lambda x: (x == 0).sum(),
        ),
    )

    summary.to_csv(OUTPUT_DIR / "seizure_duration_summary.csv")
    print("\n=== Seizure duration summary ===")
    print(summary.to_string())
    print("\nResults saved to:", OUTPUT_DIR)
    print("PASS: Seizure duration analysis completed.")


if __name__ == "__main__":
    main()
