import argparse
import pickle
from pathlib import Path

import pyedflib

from scripts.preprocess_szcore_one import (
    FS,
    WINDOW_SECONDS,
    SAMPLES_PER_WINDOW,
    CHANNELS,
    load_seizures,
)

from scripts.eeg_montage import (
    prepare_edf_channels,
    read_edf_bipolar,
)

from scripts.chbmit_splits import get_split


AUGMENTATION_STRIDE = 5
SEIZURE_MARGIN = 1


def get_augmented_starts(seizures, total_samples):
    """
    Identify additional seizure-window start samples.
    """
    recording_duration = total_samples / FS
    starts = set()

    for seizure_start, seizure_end in seizures:

        if not 0 <= seizure_start < seizure_end <= recording_duration:
            raise ValueError(
                f"Invalid seizure interval: "
                f"{seizure_start}, {seizure_end}"
            )

        first_sample = round(
            (seizure_start - SEIZURE_MARGIN) * FS
        )

        stop_sample = round(
            (seizure_end + SEIZURE_MARGIN) * FS
        )

        for start_sample in range(
            first_sample,
            stop_sample,
            AUGMENTATION_STRIDE * FS,
        ):

            end_sample = start_sample + SAMPLES_PER_WINDOW

            # Reject incomplete windows
            if start_sample < 0 or end_sample > total_samples:
                continue

            # Reject windows already present in Run 01
            if start_sample % SAMPLES_PER_WINDOW == 0:
                continue

            start_time = start_sample / FS
            end_time = end_sample / FS

            # Require actual seizure overlap
            if not any(
                start_time < end and end_time > start
                for start, end in seizures
            ):
                continue

            # Avoid duplicate augmented windows
            starts.add(start_sample)

    return sorted(starts)


def augment_recording(edf_path, output_dir):
    """
    Generate additional positive windows from one recording.
    """

    events_path = edf_path.with_name(
        edf_path.name.replace("_eeg.edf", "_events.tsv")
    )

    seizures = load_seizures(events_path)

    if not seizures:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)

    with pyedflib.EdfReader(str(edf_path)) as edf:

        indices, labels, total_samples = prepare_edf_channels(
            edf, CHANNELS, FS
        )

        starts = get_augmented_starts(
            seizures, total_samples
        )

        for start_sample in starts:

            X = read_edf_bipolar(
                edf,
                indices,
                labels,
                CHANNELS,
                start=start_sample,
                n=SAMPLES_PER_WINDOW,
            )

            output_file = output_dir / (
                f"{edf_path.stem}_augmented_"
                f"{start_sample:010d}.pkl"
            )

            temporary_file = output_file.with_suffix(".pkl.tmp")

            with temporary_file.open("wb") as f:
                pickle.dump(
                    {"X": X, "y": 1},
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

            temporary_file.replace(output_file)

    print(
        f"{edf_path.name}: {len(starts)} additional windows",
        flush=True,
    )

    return len(starts)


def augment_dataset(dataset_dir, output_dir):
    """
    Generate additional seizure windows exclusively
    for CHB-MIT training patients.
    """

    recordings = sorted(dataset_dir.rglob("*_eeg.edf"))

    if not recordings:
        raise ValueError("No EEG recordings found.")

    training_recordings = []

    for edf_path in recordings:

        relative_path = edf_path.relative_to(dataset_dir)
        subject = int(relative_path.parts[0].removeprefix("sub-"))

        if get_split(subject) == "train":
            training_recordings.append(edf_path)

    if not training_recordings:
        raise ValueError("No training recordings found.")

    total_augmented = 0
    augmented_recordings = 0

    for edf_path in training_recordings:

        count = augment_recording(edf_path, output_dir)

        total_augmented += count
        augmented_recordings += int(count > 0)

    print("\n=== Final summary ===")
    print("Training recordings:", len(training_recordings))
    print("Recordings augmented:", augmented_recordings)
    print("Additional seizure windows:", total_augmented)
    print("Output directory:", output_dir)
    print("PASS: Seizure augmentation completed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset-dir", type=Path, required=True
    )

    parser.add_argument(
        "--output-dir", type=Path, required=True
    )

    args = parser.parse_args()

    augment_dataset(args.dataset_dir, args.output_dir)
