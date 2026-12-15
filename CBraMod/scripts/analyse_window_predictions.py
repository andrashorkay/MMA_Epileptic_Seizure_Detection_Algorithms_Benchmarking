import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from scripts.preprocess_szcore_one import load_seizures

WINDOW_SECONDS = 10
THRESHOLD = 0.5


def calculate_metrics(y, p):
    """Calculate threshold-dependent and threshold-independent window-level metrics."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=float)

    # Apply the original CBraMod classification threshold
    predicted = p > THRESHOLD

    # Calculate the confusion matrix counts
    tp = int(np.sum(predicted & y))
    fp = int(np.sum(predicted & ~y))
    tn = int(np.sum(~predicted & ~y))
    fn = int(np.sum(~predicted & y))

    n_positive = tp + fn
    n_negative = tn + fp

    roc_auc = np.nan
    pr_auc = np.nan

    # Calculate AUC metrics from unthresholded probabilities.
    # Restrict their calculation to observations containing both classes.
    if n_positive > 0 and n_negative > 0:
        roc_auc = roc_auc_score(y, p)

        # Calculate PR-AUC using trapezoidal integration of the
        # precision-recall curve rather than average precision
        precision, recall, _ = precision_recall_curve(y, p)
        pr_auc = auc(recall, precision)

    return {
        "windows": len(y),
        "seizure_windows": n_positive,
        "background_windows": n_negative,
        "prevalence": n_positive / len(y),
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "sensitivity": (tp / n_positive if n_positive else np.nan),
        "specificity": (tn / n_negative if n_negative else np.nan),
        "precision": (tp / (tp + fp) if tp + fp else 0.0),
        "F1": (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        # Normalise false positives by the total duration of evaluated windows
        "FP_windows_per_hour": (fp / (len(y) * WINDOW_SECONDS / 3600)),
    }


def analyse_dataset(predictions_dir, annotations_dir, dataset_name, output_dir):
    """
    Evaluate non-overlapping window predictions at recording, patient
    and pooled dataset levels.
    """
    prediction_files = sorted(predictions_dir.rglob("*_eeg_stride-1_predictions.csv"))

    if not prediction_files:
        raise ValueError("No prediction files found.")

    patient_data = {}
    recording_results = []
    skipped_recordings = 0

    for i, prediction_file in enumerate(prediction_files, start=1):
        relative = prediction_file.relative_to(predictions_dir)

        patient = relative.parts[0]

        # Locate the corresponding reference annotation using the BIDS structure
        annotation_file = (
            annotations_dir
            / relative.parent
            / prediction_file.name.replace(
                "_eeg_stride-1_predictions.csv", "_events.tsv"
            )
        )

        if not annotation_file.is_file():
            raise FileNotFoundError(annotation_file)

        df = pd.read_csv(prediction_file)

        # Exclude recordings without complete inference windows
        if df.empty:
            skipped_recordings += 1
            continue

        # Reproduce the original non-overlapping windows.
        df = df[df["onset"] % WINDOW_SECONDS == 0]

        if df.empty:
            skipped_recordings += 1
            continue

        onsets = df["onset"].to_numpy()
        probabilities = df["seizure_probability"].to_numpy()

        if not np.isfinite(probabilities).all():
            raise ValueError(f"Invalid probabilities: {prediction_file}")

        seizures = load_seizures(annotation_file)
        labels = np.zeros(len(onsets), dtype=bool)

        # Identical any-overlap rule to training.
        # A window is positive if it overlaps at least one reference seizure.
        for start, end in seizures:
            labels |= (onsets < end) & (onsets + WINDOW_SECONDS > start)

        # Accumulate labels and probabilities across recordings belonging
        # to the same patient for subsequent patient-level evaluation
        if patient not in patient_data:
            patient_data[patient] = {"labels": [], "probabilities": []}

        patient_data[patient]["labels"].append(labels)
        patient_data[patient]["probabilities"].append(probabilities)
        metrics = calculate_metrics(labels, probabilities)
        recording_results.append(
            {"patient": patient, "recording": str(relative), **metrics}
        )

        if i % 500 == 0 or i == len(prediction_files):
            print(f"Processed {i}/{len(prediction_files)} recordings", flush=True)

    # Patient-level metrics.
    patient_results = []
    all_labels = []
    all_probabilities = []

    for patient, data in sorted(patient_data.items()):
        # Combine all windows belonging to a patient before calculating
        # metrics, rather than averaging individual recording metrics
        labels = np.concatenate(data["labels"])
        probabilities = np.concatenate(data["probabilities"])
        metrics = calculate_metrics(labels, probabilities)
        patient_results.append({"patient": patient, **metrics})
        all_labels.append(labels)
        all_probabilities.append(probabilities)

    if not all_labels:
        raise ValueError("No valid windows found.")
    patient_df = pd.DataFrame(patient_results)
    recording_df = pd.DataFrame(recording_results)

    # Pooled window-level metrics.
    # Combine windows across all patients, giving equal weight to each
    # window rather than each patient.
    pooled = calculate_metrics(
        np.concatenate(all_labels), np.concatenate(all_probabilities)
    )

    pooled_df = pd.DataFrame(
        [
            {
                "dataset": dataset_name,
                "recordings": len(prediction_files),
                "skipped_recordings": skipped_recordings,
                "patients": len(patient_df),
                **pooled,
            }
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save results separately at patient, recording and dataset levels
    patient_df.to_csv(output_dir / f"{dataset_name}_patient_metrics.csv", index=False)
    recording_df.to_csv(
        output_dir / f"{dataset_name}_recording_metrics.csv", index=False
    )
    pooled_df.to_csv(output_dir / f"{dataset_name}_window_metrics.csv", index=False)

    print("\n=== Pooled window-level results ===")
    print(pooled_df.T.to_string(header=False))
    print("\n=== Patient-level results ===")
    print("Patients:", len(patient_df))
    print("Patients with seizure windows:", (patient_df["seizure_windows"] > 0).sum())
    print("Patients with valid AUC:", patient_df["ROC_AUC"].notna().sum())

    # Macro-average AUC metrics across patients, excluding undefined values
    print("Mean patient ROC-AUC:", patient_df["ROC_AUC"].mean())
    print("Mean patient PR-AUC:", patient_df["PR_AUC"].mean())
    print("Patients with at least one TP:", (patient_df["TP"] > 0).sum())

    # Identify patients and recordings contributing the largest absolute
    # numbers of false-positive windows for local diagnostic analysis
    print("\n=== Patients with most false positives ===")
    print(
        patient_df.nlargest(10, "FP")[
            [
                "patient",
                "windows",
                "seizure_windows",
                "TP",
                "FP",
                "FP_windows_per_hour",
            ]
        ].to_string(index=False)
    )
    print("\n=== Recordings with most false positives ===")
    print(
        recording_df.nlargest(10, "FP")[
            ["recording", "seizure_windows", "TP", "FP"]
        ].to_string(index=False)
    )

    print("\nResults saved to:", output_dir)
    print("PASS: Window-level analysis completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    analyse_dataset(
        args.predictions_dir, args.annotations_dir, args.dataset_name, args.output_dir
    )
