import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
import torch

from scripts.eeg_montage import prepare_edf_channels
from scripts.inference_szcore_one import load_model, load_recording
from scripts.preprocess_szcore_one import CHANNELS, FS, WINDOW_SECONDS
from scripts.sliding_window_inference import sliding_window_inference


def get_expected_onsets(edf_path, stride_seconds):
    """
    Determine the expected window onsets from the EDF header,
    without loading the entire recording.
    """

    with pyedflib.EdfReader(str(edf_path)) as edf:
        _, _, total_samples = prepare_edf_channels(edf, CHANNELS, FS)
    window_samples = WINDOW_SECONDS * FS
    stride_samples = stride_seconds * FS

    # Generate the starting sample indices of all complete windows
    starts = np.arange(
        0, total_samples - window_samples + 1, stride_samples, dtype=np.int64
    )

    return starts / FS


def predictions_complete(output_path, expected_onsets):
    """
    Check whether an existing prediction file is complete
    and contains valid probabilities.
    """

    if not output_path.exists():
        return False

    try:
        df = pd.read_csv(output_path)
        required_columns = ["onset", "duration", "seizure_probability"]
        if not all(column in df.columns for column in required_columns):
            return False

        # Recordings shorter than one window should have an empty prediction file
        if len(expected_onsets) == 0:
            return df.empty

        # Verify that all expected windows are present in the correct order
        if not np.array_equal(df["onset"].to_numpy(), expected_onsets):
            return False
        if not np.all(df["duration"] == WINDOW_SECONDS):
            return False

        probabilities = df["seizure_probability"].to_numpy()
        if not np.all(np.isfinite(probabilities)):
            return False
        if not np.all((probabilities >= 0) & (probabilities <= 1)):
            return False

        return True
    except (OSError, ValueError, TypeError, KeyError):
        # Invalid or unreadable files are treated as incomplete
        return False


def inference_dataset(
    dataset_dir,
    weights_path,
    output_dir,
    subjects=None,
    stride_seconds=1,
    batch_size=64,
    device="cpu",
):
    """
    Perform sliding-window inference across a SzCORE dataset or a selected
    subset of subjects, with support for resuming interrupted inference.
    """

    if stride_seconds <= 0 or batch_size <= 0:
        raise ValueError("Stride and batch size must be positive.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    # Accept subject identifiers both with and without the BIDS prefix
    if subjects is not None:
        subjects = {
            subject if subject.startswith("sub-") else f"sub-{subject}"
            for subject in subjects
        }

    # Restrict inference to the requested subjects, or use the entire dataset
    recordings = sorted(
        [
            path
            for path in dataset_dir.rglob("*_eeg.edf")
            if subjects is None or path.name.split("_")[0] in subjects
        ]
    )
    if not recordings:
        raise ValueError("No matching EEG recordings found.")

    found_subjects = {path.name.split("_")[0] for path in recordings}

    if subjects is not None and subjects != found_subjects:
        raise ValueError(f"Missing subjects: {subjects - found_subjects}")

    subjects = found_subjects

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Dataset:", dataset_dir)
    print("Weights:", weights_path)
    print("Subjects:", sorted(subjects))
    print("Number of recordings:", len(recordings))
    print("Window duration:", WINDOW_SECONDS)
    print("Stride:", stride_seconds)
    print("Batch size:", batch_size)
    print("Device:", device)
    print("Output directory:", output_dir)

    model = None
    completed = 0
    skipped = 0
    total_windows = 0

    start_time = time.perf_counter()

    for i, edf_path in enumerate(recordings, start=1):
        recording_start = time.perf_counter()

        # Preserve the EEG-BIDS directory structure in the prediction outputs
        relative_path = edf_path.relative_to(dataset_dir)
        recording_output_dir = output_dir / relative_path.parent
        recording_output_dir.mkdir(parents=True, exist_ok=True)
        output_path = recording_output_dir / (
            f"{edf_path.stem}_stride-{stride_seconds}_predictions.csv"
        )
        expected_onsets = get_expected_onsets(edf_path, stride_seconds)

        # Retain recordings shorter than the window duration by generating
        # an empty prediction file for subsequent dataset-level evaluation
        if len(expected_onsets) == 0:
            print(
                f"WARNING: Recording shorter than "
                f"{WINDOW_SECONDS} seconds: {edf_path.name}",
                flush=True,
            )
            if predictions_complete(output_path, expected_onsets):
                skipped += 1
                continue
            df = pd.DataFrame(columns=["onset", "duration", "seizure_probability"])
            temporary_path = output_path.with_suffix(".csv.tmp")
            df.to_csv(temporary_path, index=False)
            temporary_path.replace(output_path)
            completed += 1
            print("Saved empty prediction file:", output_path, flush=True)
            continue
        print(f"\n[{i}/{len(recordings)}] {edf_path.name}", flush=True)

        # Skip recordings that have already been processed
        if predictions_complete(output_path, expected_onsets):
            skipped += 1
            total_windows += len(expected_onsets)
            print("Already completed. Skipping.", flush=True)

            continue

        # Load the model once, when first needed
        if model is None:
            print("Loading fine-tuned model...", flush=True)

            model = load_model(weights_path, device)

        # Load the original 256 Hz EEG
        eeg = load_recording(edf_path)

        # Perform sliding-window inference
        onsets, probabilities = sliding_window_inference(
            model,
            eeg,
            fs=FS,
            window_seconds=WINDOW_SECONDS,
            stride_seconds=stride_seconds,
            batch_size=batch_size,
        )

        # Verify predictions
        if not np.array_equal(onsets, expected_onsets):
            raise ValueError("Unexpected prediction onsets.")
        if probabilities.shape != onsets.shape:
            raise ValueError("Inconsistent prediction dimensions.")
        if not np.all(
            np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)
        ):
            raise ValueError("Invalid seizure probabilities.")

        # Retain unthresholded probabilities for subsequent temporal
        # aggregation and threshold optimisation
        df = pd.DataFrame(
            {
                "onset": onsets,
                "duration": WINDOW_SECONDS,
                "seizure_probability": probabilities,
            }
        )

        # Save atomically to prevent incomplete CSV files
        temporary_path = output_path.with_suffix(".csv.tmp")
        df.to_csv(temporary_path, index=False)
        temporary_path.replace(output_path)
        completed += 1
        total_windows += len(df)
        elapsed = time.perf_counter() - recording_start

        print("Recording duration:", eeg.shape[1] / FS)
        print("Number of windows:", len(df))
        print("Minimum probability:", probabilities.min())
        print("Maximum probability:", probabilities.max())
        print("Mean probability:", probabilities.mean())
        print(f"Inference time: {elapsed:.2f} seconds")
        print("Saved to:", output_path, flush=True)

        # Release the EEG array before loading the next recording
        del eeg

    elapsed = time.perf_counter() - start_time

    print("\n=== Final summary ===")
    print("Previously completed:", skipped)
    print("Newly processed:", completed)
    print("Total recordings:", completed + skipped)
    print("Total predictions:", total_windows)
    print(f"Total runtime: {elapsed / 60:.2f} minutes")
    print("Output directory:", output_dir)
    print("\nPASS: Dataset inference completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    inference_dataset(
        dataset_dir=args.dataset_dir,
        weights_path=args.weights,
        output_dir=args.output_dir,
        subjects=args.subjects,
        stride_seconds=args.stride,
        batch_size=args.batch_size,
        device=args.device,
    )
