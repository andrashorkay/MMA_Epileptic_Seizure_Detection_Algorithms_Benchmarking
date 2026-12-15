import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
import pyedflib

from scripts.eeg_montage import prepare_edf_channels, read_edf_bipolar

# Sampling frequency and window dimensions used for preprocessing
FS = 256
WINDOW_SECONDS = 10
SAMPLES_PER_WINDOW = FS * WINDOW_SECONDS

# Ordered 16-channel bipolar montage expected by the CBraMod model
CHANNELS = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
]

# Map legacy electrode names to their modern equivalents
CHANNEL_ALIASES = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}


def standardise_channel(label):
    """
    Standardise bipolar channel names by normalising capitalisation,
    removing whitespace and replacing legacy electrode names.
    """
    electrodes = label.strip().upper().split("-")

    return "-".join(
        CHANNEL_ALIASES.get(electrode.strip(), electrode.strip())
        for electrode in electrodes
    )


def load_seizures(events_path):
    """
    Extract seizure intervals from a SzCORE event annotation file.

    Parameters
    ----------
    events_path : Path
        Path to the corresponding EEG-BIDS events TSV file.

    Returns
    -------
    list of tuples
        Seizure intervals (start, end) in seconds.
    """
    seizures = []

    with events_path.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            event_type = row["eventType"].strip().lower()

            # Include all seizure types and ignore background annotations
            if event_type.startswith("sz"):
                start = float(row["onset"])
                duration = float(row["duration"])
                end = start + duration
                if not 0 <= start < end:
                    raise ValueError(f"Invalid seizure interval: {start}, {end}")
                seizures.append((start, end))

            elif event_type != "bckg":
                raise ValueError(f"Unexpected event type: {event_type}")

    return seizures


def preprocess_recording(edf_path, output_dir):
    """
    Segment an EEG recording into labelled, non-overlapping 10-second
    windows using the CBraMod bipolar montage.

    Parameters
    ----------
    edf_path : Path
        Path to the EEG-BIDS recording in EDF format.
    output_dir : Path
        Destination directory for the preprocessed windows.

    Notes
    -----
    Each window is saved as a pickle file containing the EEG signal
    X of shape (16, 2560) and a binary seizure label y.
    """
    events_path = edf_path.with_name(edf_path.name.replace("_eeg.edf", "_events.tsv"))

    if not edf_path.exists():
        raise FileNotFoundError(edf_path)

    if not events_path.exists():
        raise FileNotFoundError(events_path)

    seizures = load_seizures(events_path)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Recording:", edf_path.name)
    print("Seizure intervals:", seizures)

    window_labels = []

    with pyedflib.EdfReader(str(edf_path)) as edf:
        indices, labels, total_samples = prepare_edf_channels(edf, CHANNELS, FS)
        recording_duration = total_samples / FS

        # Retain only complete windows; discard any remaining partial window
        n_windows = total_samples // SAMPLES_PER_WINDOW

        for start, end in seizures:
            assert 0 <= start < end <= recording_duration

        for i in range(n_windows):
            start_sample = i * SAMPLES_PER_WINDOW
            start_time = i * WINDOW_SECONDS
            end_time = start_time + WINDOW_SECONDS

            # Extract the window in the required bipolar channel order
            X = read_edf_bipolar(
                edf, indices, labels, CHANNELS, start=start_sample, n=SAMPLES_PER_WINDOW
            )

            assert X.shape == (16, 2560)
            assert np.isfinite(X).all()

            # Label a window as positive if it overlaps any reference seizure,
            # including seizures that completely contain the window
            y = int(
                any(
                    start_time < seizure_end and end_time > seizure_start
                    for seizure_start, seizure_end in seizures
                )
            )

            window_labels.append(y)

            # Preserve the 256 Hz signal; resampling and scaling are
            # performed subsequently by the CBraMod dataset loader
            output_file = output_dir / f"{edf_path.stem}_window_{i:04d}.pkl"
            with output_file.open("wb") as f:
                pickle.dump({"X": X, "y": y}, f, protocol=pickle.HIGHEST_PROTOCOL)

    window_labels = np.asarray(window_labels)

    assert len(window_labels) == n_windows

    print("\nTotal windows:", n_windows)
    print("Seizure windows:", np.sum(window_labels == 1))
    print("Non-seizure windows:", np.sum(window_labels == 0))
    print("Output directory:", output_dir)
    print("\nPASS: SzCORE recording preprocessing.")


# Entry point for command-line execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--edf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    preprocess_recording(args.edf, args.output_dir)
