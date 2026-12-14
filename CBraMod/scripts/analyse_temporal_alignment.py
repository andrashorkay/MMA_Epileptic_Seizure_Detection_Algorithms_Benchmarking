import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scripts.preprocess_szcore_one import load_seizures
from scripts.analyse_window_predictions import calculate_metrics


WINDOW_SECONDS = 10

DATASETS = {
    "chbmit": {
        "label": "CHB-MIT test",
        "predictions": "test_predictions",
        "annotations": "data/szcore_chbmit_test_annotations",
    },
    "siena": {
        "label": "Siena",
        "predictions": "cross_dataset/siena_predictions",
        "annotations": "data/szcore_siena_annotations",
    },
    "seizeit": {
        "label": "SeizeIT",
        "predictions": "cross_dataset/seizeit_predictions",
        "annotations": "data/szcore_seizeit_annotations",
    },
    "tuh": {
        "label": "TUH",
        "predictions": "cross_dataset/tuh_predictions",
        "annotations": "data/szcore_tuh_annotations",
    },
}

COLOURS = {
    "chbmit": "#4C78A8",
    "siena": "#F58518",
    "seizeit": "#54A24B",
    "tuh": "#B279A2",
}


def analyse_dataset(predictions_dir, annotations_dir):
    files = sorted(
        predictions_dir.rglob(
            "*_eeg_stride-1_predictions.csv"
        )
    )

    if not files:
        raise ValueError(
            f"No predictions found: {predictions_dir}"
        )

    offset_data = {
        offset: {
            "labels": [],
            "probabilities": [],
        }
        for offset in range(WINDOW_SECONDS)
    }

    for i, path in enumerate(files, start=1):
        relative = path.relative_to(predictions_dir)

        annotation_path = (
            annotations_dir
            / relative.parent
            / path.name.replace(
                "_eeg_stride-1_predictions.csv",
                "_events.tsv",
            )
        )

        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)

        df = pd.read_csv(path)

        if df.empty:
            continue

        onsets = df["onset"].to_numpy()

        probabilities = df[
            "seizure_probability"
        ].to_numpy()

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Invalid probabilities: {path}"
            )

        if not np.allclose(onsets, np.round(onsets)):
            raise ValueError(
                f"Non-integer prediction onsets: {path}"
            )

        seizures = load_seizures(annotation_path)

        labels = np.zeros(
            len(onsets), dtype=bool
        )

        for start, end in seizures:
            labels |= (
                (onsets < end)
                & (onsets + WINDOW_SECONDS > start)
            )

        for offset in range(WINDOW_SECONDS):
            mask = (
                onsets.astype(int) % WINDOW_SECONDS
                == offset
            )

            if mask.any():
                offset_data[offset]["labels"].append(
                    labels[mask]
                )

                offset_data[offset]["probabilities"].append(
                    probabilities[mask]
                )

        if i % 500 == 0 or i == len(files):
            print(
                f"Processed {i}/{len(files)} recordings",
                flush=True,
            )

    results = []

    for offset, data in offset_data.items():
        if not data["labels"]:
            raise ValueError(
                f"No windows for offset {offset}"
            )

        labels = np.concatenate(data["labels"])

        probabilities = np.concatenate(
            data["probabilities"]
        )

        metrics = calculate_metrics(
            labels, probabilities
        )

        results.append({
            "offset": offset,
            **metrics,
        })

    return pd.DataFrame(results)


def plot_alignment(results, output_dir):
    metrics = [
        ("ROC_AUC", "ROC-AUC"),
        ("PR_AUC", "PR-AUC"),
        ("sensitivity", "Sensitivity at threshold 0.5"),
    ]

    for metric, title in metrics:
        fig, ax = plt.subplots(figsize=(9, 5))

        for name, config in DATASETS.items():
            selected = (
                results[results["dataset"] == name]
                .sort_values("offset")
            )

            ax.plot(
                selected["offset"],
                selected[metric] * 100,
                marker="o",
                linewidth=1.8,
                markersize=5,
                label=config["label"],
                color=COLOURS[name],
            )

        if metric == "ROC_AUC":
            ax.axhline(
                50,
                color="black",
                linestyle="--",
                linewidth=1,
                label="Random ranking",
            )

        ax.set_xticks(range(WINDOW_SECONDS))

        ax.set_xlabel(
            "Starting offset of non-overlapping windows (s)"
        )

        ax.set_ylabel(f"{title} (%)")

        ax.set_title(
            f"Influence of temporal alignment on {title}",
            fontweight="bold",
        )

        ax.grid(alpha=0.25)
        ax.legend(frameon=False)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()

        path = (
            output_dir
            / f"temporal_alignment_{metric.lower()}.png"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved: {path}")


def main(run_dir, output_dir):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = []

    for name, config in DATASETS.items():
        print(f"\n=== {config['label']} ===")

        results = analyse_dataset(
            run_dir / config["predictions"],
            Path(config["annotations"]),
        )

        results["dataset"] = name

        all_results.append(results)

        print(
            results[
                [
                    "offset",
                    "windows",
                    "seizure_windows",
                    "ROC_AUC",
                    "PR_AUC",
                    "sensitivity",
                    "FP",
                ]
            ].to_string(index=False)
        )

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    combined.to_csv(
        output_dir / "temporal_alignment_metrics.csv",
        index=False,
    )

    summary = (
        combined.groupby("dataset")[
            ["ROC_AUC", "PR_AUC", "sensitivity"]
        ]
        .agg(["min", "max", "mean", "std"])
    )

    summary.to_csv(
        output_dir / "temporal_alignment_summary.csv"
    )

    plot_alignment(combined, output_dir)

    print("\n=== Summary ===")
    print(summary.to_string())

    print("\nPASS: Temporal alignment analysis completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    main(args.run_dir, args.output_dir)
