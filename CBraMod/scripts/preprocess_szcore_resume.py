import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyedflib

from scripts.chbmit_splits import get_split
from scripts.preprocess_szcore_one import (
    CHANNELS,
    FS,
    SAMPLES_PER_WINDOW,
    load_seizures,
    preprocess_recording,
    standardise_channel,
)


def main(input_root: Path, output_root: Path):
    recordings = sorted(input_root.rglob("*_eeg.edf"))
    if not recordings:
        raise FileNotFoundError("No EEG recordings found")

    metadata = []
    errors = []

    # Check all recording headers before preprocessing
    print("=== Dataset compatibility check ===")

    for path in recordings:
        try:
            subject = int(path.name.split("_")[0].replace("sub-", ""))
            split = get_split(subject)
            with pyedflib.EdfReader(str(path)) as edf:
                labels = [standardise_channel(label) for label in edf.getSignalLabels()]
                missing = [ch for ch in CHANNELS if ch not in labels]
                duplicates = [ch for ch in CHANNELS if labels.count(ch) > 1]
                if missing or duplicates:
                    raise ValueError(f"Missing: {missing}; duplicates: {duplicates}")

                indices = [labels.index(ch) for ch in CHANNELS]
                for idx in indices:
                    assert edf.getSampleFrequency(idx) == FS
                    assert edf.getPhysicalDimension(idx) == "uV"

                samples = edf.getNSamples()
                assert len({int(samples[idx]) for idx in indices}) == 1

                total_samples = int(samples[indices[0]])
                n_windows = total_samples // SAMPLES_PER_WINDOW
                duration = total_samples / FS

            events_path = path.with_name(path.name.replace("_eeg.edf", "_events.tsv"))
            seizures = load_seizures(events_path)
            for start, end in seizures:
                assert 0 <= start < end <= duration

            metadata.append((path, split, n_windows))

        except Exception as exc:
            errors.append((path.name, str(exc)))
            print("ERROR:", path.name, repr(exc))

    print("Compatible recordings:", len(metadata))
    print("Incompatible recordings:", len(errors))

    if errors:
        raise RuntimeError("Dataset compatibility check failed")

    print("PASS: All recordings are compatible.")

    # Index existing files without repeatedly scanning directories
    existing = defaultdict(set)

    for split in ("train", "val", "test"):
        directory = output_root / split

        if directory.exists():
            for path in directory.glob("*.pkl"):
                recording = path.name.rsplit("_window_", 1)[0]
                existing[(split, recording)].add(path.name)

    # Expected size of a complete pickle file
    expected_sizes = {
        len(
            pickle.dumps(
                {
                    "X": np.zeros((16, SAMPLES_PER_WINDOW)),
                    "y": label,
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )
        for label in (0, 1)
    }

    skipped = 0
    processed = 0
    print("\n=== Resuming preprocessing ===")

    for i, (path, split, n_windows) in enumerate(metadata, 1):
        output_dir = output_root / split
        expected = {f"{path.stem}_window_{j:04d}.pkl" for j in range(n_windows)}
        present = existing[(split, path.stem)]

        if present - expected:
            raise ValueError(f"Unexpected output files for {path.name}")

        complete = (
            n_windows > 0
            and present == expected
            and all(
                (output_dir / name).stat().st_size in expected_sizes
                for name in expected
            )
        )

        if complete:
            skipped += 1
            print(f"[{i}/{len(metadata)}] SKIP: {path.name}")
            continue

        print(f"[{i}/{len(metadata)}] PROCESS: {path.name}")

        preprocess_recording(path, output_dir)
        processed += 1

    print("\n=== Final summary ===")
    print("Previously completed:", skipped)
    print("Newly processed:", processed)
    print("Total recordings:", skipped + processed)
    print("PASS: Full dataset preprocessing completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate and resume SzCORE CHB-MIT preprocessing."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    main(input_root=args.input_root, output_root=args.output_root)
