from pathlib import Path
import argparse
import pickle
import re

import numpy as np
import pyedflib


parser = argparse.ArgumentParser()
parser.add_argument("--edf", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, default=Path("data/chbmit_smoke/train"))
args = parser.parse_args()

edf_path = args.edf
subject = edf_path.stem.split("_")[0]
summary_path = edf_path.parent / f"{subject}-summary.txt"

assert edf_path.exists(), f"EDF not found: {edf_path}"
assert summary_path.exists(), f"Summary not found: {summary_path}"

output_dir = args.output_dir
output_dir.mkdir(parents=True, exist_ok=True)

fs = 256
window_seconds = 10
samples_per_window = fs * window_seconds

channels = [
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


def load_seizures(summary_path, edf_name):

    text = summary_path.read_text()
    sections = text.split("File Name: ")

    recording_section = None

    for section in sections[1:]:
        if section.splitlines()[0].strip() == edf_name:
            recording_section = section
            break

    if recording_section is None:
        raise ValueError(f"Recording not found: {edf_name}")

    count_match = re.search(r"Number of Seizures in File:\s*(\d+)", recording_section)

    if count_match is None:
        raise ValueError("Seizure count not found")

    expected_count = int(count_match.group(1))

    starts = re.findall(
        r"Seizure(?: \d+)? Start Time:\s*(\d+) seconds", recording_section
    )

    ends = re.findall(r"Seizure(?: \d+)? End Time:\s*(\d+) seconds", recording_section)

    if len(starts) != expected_count or len(ends) != expected_count:
        raise ValueError("Inconsistent seizure annotations")

    seizures = [(int(start), int(end)) for start, end in zip(starts, ends)]

    for start, end in seizures:
        if start >= end:
            raise ValueError("Invalid seizure interval")

    return seizures


seizures = load_seizures(summary_path, edf_path.name)

print("Recording:", edf_path.name)
print("Seizure intervals:", seizures)

window_labels = []

with pyedflib.EdfReader(str(edf_path)) as edf:
    labels = edf.getSignalLabels()

    missing_channels = [channel for channel in channels if channel not in labels]

    if missing_channels:
        raise ValueError(
            f"Missing required channels in {edf_path.name}: {missing_channels}"
        )

    indices = [labels.index(ch) for ch in channels]

    for idx in indices:
        assert edf.getSampleFrequency(idx) == fs

    sample_counts = edf.getNSamples()
    assert len(set(int(sample_counts[idx]) for idx in indices)) == 1

    total_samples = int(sample_counts[indices[0]])
    n_windows = total_samples // samples_per_window

    recording_duration = total_samples / fs

    for seizure_start, seizure_end in seizures:
        if not 0 <= seizure_start < seizure_end <= recording_duration:
            raise ValueError(
                f"Invalid seizure interval in {edf_path.name}: "
                f"({seizure_start}, {seizure_end}), "
                f"recording duration: {recording_duration}"
            )

    for i in range(n_windows):
        start_sample = i * samples_per_window
        start_time = i * window_seconds
        end_time = start_time + window_seconds

        X = np.stack(
            [
                edf.readSignal(idx, start=start_sample, n=samples_per_window)
                for idx in indices
            ]
        )

        assert X.shape == (16, 2560)
        assert np.isfinite(X).all()

        # Positive if the window overlaps any seizure
        y = int(
            any(
                start_time < seizure_end and end_time > seizure_start
                for seizure_start, seizure_end in seizures
            )
        )

        window_labels.append(y)

        output_file = output_dir / f"{edf_path.stem}_window_{i:04d}.pkl"

        with open(output_file, "wb") as f:
            pickle.dump({"X": X, "y": y}, f, protocol=pickle.HIGHEST_PROTOCOL)


window_labels = np.array(window_labels)

saved_files = list(output_dir.glob(f"{edf_path.stem}_window_*.pkl"))

assert len(saved_files) == n_windows
assert len(window_labels) == n_windows
assert np.isin(window_labels, [0, 1]).all()

if not seizures:
    assert np.sum(window_labels == 1) == 0

print("\nTotal windows:", len(window_labels))
print("Seizure windows:", np.sum(window_labels == 1))
print("Non-seizure windows:", np.sum(window_labels == 0))
print("Saved files:", len(saved_files))
print("Output directory:", output_dir)

print("\nPASS: Automatic annotation loading and preprocessing.")
