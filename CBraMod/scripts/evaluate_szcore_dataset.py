import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.aggregate_predictions import aggregate_predictions
from scripts.preprocess_szcore_one import load_seizures
from scripts.score_predictions import score_predictions

METHODS = ["baseline", "last", "centre", "mean", "maximum"]


def safe_divide(numerator, denominator):
    """Return NaN for undefined metrics rather than assigning a value of zero."""
    return numerator / denominator.replace(0, np.nan)


def evaluate_dataset(
    predictions_dir,
    annotations_dir,
    output_dir,
    thresholds,
    strides=(1, 2, 3, 4, 5, 10),
):
    """
    Evaluate combinations of sliding-window strides, temporal aggregation
    methods and classification thresholds using SzCORE scoring.
    """
    strides = sorted(set(strides))
    if not strides or any(s < 1 or s > 10 for s in strides):
        raise ValueError("Strides must be between 1 and 10 seconds.")
    if 10 not in strides:
        raise ValueError("Include stride 10 for the original baseline.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Reuse stride-1 predictions to evaluate larger strides without
    # repeating model inference
    suffix = "_eeg_stride-1_predictions.csv"
    prediction_files = sorted(predictions_dir.rglob(f"*{suffix}"))
    if not prediction_files:
        raise ValueError("No prediction files found.")

    # Verify correspondence between predictions and annotations
    expected_references = {
        path.relative_to(annotations_dir)
        for path in annotations_dir.rglob("*_events.tsv")
    }

    matched_references = {
        path.relative_to(predictions_dir).with_name(
            path.name.replace(suffix, "_events.tsv")
        )
        for path in prediction_files
    }

    if expected_references != matched_references:
        raise ValueError(
            "Prediction and reference files do not match.\n"
            f"Missing predictions: "
            f"{expected_references - matched_references}\n"
            f"Missing references: "
            f"{matched_references - expected_references}"
        )

    results = []

    print("Recordings:", len(prediction_files))
    print("Aggregation methods:", len(METHODS))
    print("Thresholds:", len(thresholds))
    print("Strides:", strides)

    for i, predictions_path in enumerate(prediction_files, start=1):
        relative_path = predictions_path.relative_to(predictions_dir)

        # Retain the subject identifier for subsequent patient-level aggregation
        subject = relative_path.parts[0]

        events_path = annotations_dir / (
            relative_path.with_name(
                predictions_path.name.replace(suffix, "_events.tsv")
            )
        )

        predictions = pd.read_csv(predictions_path)
        annotations = pd.read_csv(events_path, sep="\t")

        # Obtain recording duration from reference annotations
        durations = annotations["recordingDuration"].unique()

        if len(durations) != 1:
            raise ValueError(f"Inconsistent duration: {events_path}")

        duration = float(durations[0])

        if not np.isfinite(duration) or duration < 10:
            raise ValueError(f"Invalid duration: {events_path}")

        # Match the integer-second resolution of SzCORE scoring
        recording_seconds = int(duration)
        seizures = load_seizures(events_path)

        # Evaluate each sliding-window stride
        for stride in strides:
            # Aggregate probabilities once per recording and stride
            aggregated = aggregate_predictions(
                onsets=predictions["onset"].to_numpy(),
                probabilities=predictions["seizure_probability"].to_numpy(),
                recording_seconds=recording_seconds,
                stride_seconds=stride,
            )

            for method in METHODS:
                # The original baseline is independent of stride
                if method == "baseline" and stride != 10:
                    continue

                probabilities = aggregated[method].to_numpy()

                # Evaluate every threshold using the same aggregated probabilities
                for threshold in thresholds:
                    scores = score_predictions(
                        probabilities, seizures, threshold=threshold
                    )

                    results.append(
                        {
                            "subject": subject,
                            "recording": str(relative_path),
                            "stride": stride,
                            "method": method,
                            "threshold": threshold,
                            **scores,
                        }
                    )

        print(f"[{i}/{len(prediction_files)}] {predictions_path.name}", flush=True)

    # Save individual recording results
    recording_results = pd.DataFrame(results)
    recording_results.to_csv(output_dir / "recording_metrics.csv", index=False)

    # Aggregate counts across recordings for each patient
    count_columns = [
        "sample_tp",
        "sample_fp",
        "sample_fn",
        "event_tp",
        "event_fp",
        "event_fn",
        "recording_seconds",
    ]

    # Combine classification counts and recording durations separately
    # for each patient and inference configuration
    subject_results = recording_results.groupby(
        ["subject", "stride", "method", "threshold"], as_index=False
    )[count_columns].sum()

    # Calculate patient-level metrics from accumulated counts rather than
    # averaging the metrics of individual recordings
    for prefix in ["sample", "event"]:
        tp = subject_results[f"{prefix}_tp"]
        fp = subject_results[f"{prefix}_fp"]
        fn = subject_results[f"{prefix}_fn"]

        subject_results[f"{prefix}_sensitivity"] = safe_divide(tp, tp + fn)
        subject_results[f"{prefix}_precision"] = safe_divide(tp, tp + fp)
        subject_results[f"{prefix}_f1"] = safe_divide(2 * tp, 2 * tp + fp + fn)

    # Normalise false-positive event counts by recording duration in days
    subject_results["false_alarms_per_day"] = (
        subject_results["event_fp"] / subject_results["recording_seconds"] * 86400
    )

    # At 1 Hz, each false-positive sample corresponds to one second
    # incorrectly classified as seizure activity
    # 86400 is the number of seconds in a day
    subject_results["false_positive_seconds_per_day"] = (
        subject_results["sample_fp"] / subject_results["recording_seconds"] * 86400
    )

    subject_results.to_csv(output_dir / "subject_metrics.csv", index=False)

    # Average metrics across patients
    metric_columns = [
        "sample_sensitivity",
        "sample_precision",
        "sample_f1",
        "event_sensitivity",
        "event_precision",
        "event_f1",
        "false_alarms_per_day",
        "false_positive_seconds_per_day",
    ]

    # Macro-average patient-level metrics to give equal weight to each
    # patient with a defined metric, excluding NaN values
    dataset_results = subject_results.groupby(
        ["stride", "method", "threshold"], as_index=False
    )[metric_columns].mean()

    # Rank configurations by event-based F1
    # Prefer fewer false alarms per day when event F1 scores are equal
    dataset_results = dataset_results.sort_values(
        ["event_f1", "false_alarms_per_day"], ascending=[False, True]
    )

    dataset_results.to_csv(output_dir / "dataset_metrics.csv", index=False)

    # Best threshold for every stride-method combination
    best_per_stride_method = dataset_results.groupby(
        ["stride", "method"], sort=False
    ).head(1)

    best_per_stride_method.to_csv(
        output_dir / "best_per_stride_method.csv", index=False
    )

    # Best configuration for each stride
    best_per_stride = dataset_results.groupby("stride", sort=False).head(1)
    best_per_stride.to_csv(output_dir / "best_per_stride.csv", index=False)

    # Best configuration for each aggregation method
    best_per_method = dataset_results.groupby("method", sort=False).head(1)

    best_per_method.to_csv(output_dir / "best_per_method.csv", index=False)
    print("\n=== Best configuration per stride and method ===")
    print(
        best_per_stride_method.sort_values(
            ["stride", "event_f1"], ascending=[True, False]
        ).to_string(index=False)
    )

    print("\n=== Best configuration per stride ===")
    print(best_per_stride.sort_values("stride").to_string(index=False))
    print("\n=== Best configuration per method ===")
    print(best_per_method.to_string(index=False))
    print("\n=== Overall best configuration ===")
    print(dataset_results.iloc[0].to_string())
    print("\nResults saved to:", output_dir)
    print("PASS: Dataset evaluation completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-thresholds", type=int, default=121)
    parser.add_argument("--strides", type=int, nargs="+", default=[1, 2, 3, 4, 5, 10])
    args = parser.parse_args()

    # Search thresholds logarithmically to capture very small probabilities,
    # explicitly retaining the original classification threshold of 0.5
    thresholds = np.unique(
        np.concatenate([np.logspace(-12, 0, args.n_thresholds), [0.5]])
    )

    evaluate_dataset(
        predictions_dir=args.predictions_dir,
        annotations_dir=args.annotations_dir,
        output_dir=args.output_dir,
        thresholds=thresholds,
        strides=args.strides,
    )
