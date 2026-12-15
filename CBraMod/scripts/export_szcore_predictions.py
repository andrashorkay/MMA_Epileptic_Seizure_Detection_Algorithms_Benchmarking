import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.aggregate_predictions import aggregate_predictions


def mask_to_events(mask):
    """
    Convert a binary second-level mask into seizure intervals.
    """
    mask = np.asarray(mask, dtype=np.int8)

    # Pad with zeros to capture seizures starting or ending at recording boundaries
    transitions = np.diff(np.concatenate([[0], mask, [0]]))

    # Positive transitions indicate seizure onsets and negative transitions
    # indicate exclusive seizure endpoints
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return list(zip(starts, ends))


def export_predictions(
    predictions_dir, annotations_dir, configurations_path, output_dir
):
    """
    Convert window-level predictions into SzCORE-compatible event annotations
    using the inference configurations selected during validation.
    """

    # Load the frozen aggregation methods, strides and thresholds
    with configurations_path.open() as f:
        configurations = json.load(f)

    # Use stride-1 predictions to reconstruct predictions at the required strides
    suffix = "_eeg_stride-1_predictions.csv"
    prediction_files = sorted(predictions_dir.rglob(f"*{suffix}"))
    if not prediction_files:
        raise ValueError("No prediction files found.")

    # Verify correspondence between predictions and references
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
        raise ValueError("Prediction and annotation files do not match.")

    # Required columns for the SzCORE event annotation format
    columns = [
        "onset",
        "duration",
        "eventType",
        "confidence",
        "channels",
        "dateTime",
        "recordingDuration",
    ]

    exported = 0

    for i, predictions_path in enumerate(prediction_files, start=1):
        relative_path = predictions_path.relative_to(predictions_dir)
        events_relative_path = relative_path.with_name(
            predictions_path.name.replace(suffix, "_events.tsv")
        )

        events_path = annotations_dir / events_relative_path
        reference = pd.read_csv(events_path, sep="\t")
        predictions = pd.read_csv(predictions_path)

        # Obtain recording metadata
        durations = reference["recordingDuration"].unique()
        dates = reference["dateTime"].unique()

        if len(durations) != 1 or len(dates) != 1:
            raise ValueError(f"Inconsistent metadata: {events_path}")

        duration = float(durations[0])
        date_time = dates[0]

        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid duration: {events_path}")

        # Truncate the recording duration to match SzCORE's 1 Hz scoring resolution
        recording_seconds = int(duration)

        # Empty prediction files are valid only for recordings shorter
        # than the 10-second inference window
        if predictions.empty and duration >= 10:
            raise ValueError(
                f"Missing predictions for complete windows: {predictions_path}"
            )

        if not predictions.empty and duration < 10:
            raise ValueError(
                f"Unexpected predictions for short recording: {predictions_path}"
            )

        if duration < 10:
            print(
                f"WARNING: Short recording ({duration:.2f} s): {predictions_path.name}",
                flush=True,
            )

        # Cache aggregated predictions for each required stride
        aggregated_by_stride = {}

        for name, config in configurations.items():
            method = config["method"]
            stride = config["stride"]
            threshold = config["threshold"]

            if not 0 < threshold <= 1:
                raise ValueError(f"Invalid threshold: {name}")

            # Retain short recordings in the evaluation as background predictions
            if duration < 10:
                events = []

            else:
                # Aggregate only once per required stride
                if stride not in aggregated_by_stride:
                    aggregated_by_stride[stride] = aggregate_predictions(
                        onsets=predictions["onset"].to_numpy(),
                        probabilities=predictions["seizure_probability"].to_numpy(),
                        recording_seconds=recording_seconds,
                        stride_seconds=stride,
                    )

                aggregated = aggregated_by_stride[stride]
                probabilities = aggregated[method].to_numpy()

                # Same boundary convention as validation scoring
                probabilities = np.nan_to_num(probabilities, nan=0.0)

                # Apply frozen threshold (frozen during validation)
                mask = probabilities > threshold
                events = mask_to_events(mask)
            rows = []

            # Convert consecutive positive seconds into seizure annotations
            for start, end in events:
                rows.append(
                    {
                        "onset": int(start),
                        "duration": int(end - start),
                        "eventType": "sz",
                        "confidence": "n/a",
                        "channels": "all",
                        "dateTime": date_time,
                        "recordingDuration": duration,
                    }
                )

            # Recordings without predicted seizures
            # Represent the entire recording as background to ensure that
            # recordings without detections remain included in official scoring
            if not rows:
                rows.append(
                    {
                        "onset": 0,
                        "duration": duration,
                        "eventType": "bckg",
                        "confidence": "n/a",
                        "channels": "all",
                        "dateTime": date_time,
                        "recordingDuration": duration,
                    }
                )

            # Preserve the reference directory structure within each configuration
            output_path = output_dir / name / events_relative_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows, columns=columns).to_csv(
                output_path, sep="\t", index=False
            )
            exported += 1

        print(f"[{i}/{len(prediction_files)}] {predictions_path.name}", flush=True)

    print("\n=== Final summary ===")
    print("Recordings:", len(prediction_files))
    print("Configurations:", len(configurations))
    print("Exported annotation files:", exported)
    print("Output directory:", output_dir)
    print("PASS: SzCORE annotation export completed.")


# parser to allow argument parsing when the script is run directly
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--configurations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    export_predictions(
        predictions_dir=args.predictions_dir,
        annotations_dir=args.annotations_dir,
        configurations_path=args.configurations,
        output_dir=args.output_dir,
    )
