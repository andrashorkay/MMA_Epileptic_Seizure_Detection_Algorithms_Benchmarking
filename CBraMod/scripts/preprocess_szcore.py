import argparse
import subprocess
import sys
from pathlib import Path
from scripts.chbmit_splits import get_split


def preprocess_all(input_root, output_root, execute=False):
    """
    Preprocess all EEG recordings in the input_root directory and save the results to output_root.
    """
    # recordings are sorted to ensure consistent processing order
    recordings = sorted(input_root.rglob("*_eeg.edf"))
    if not recordings:
        raise FileNotFoundError(f"No EEG recordings found in {input_root}")

    # Initialize counters for each split: train, val, test
    counts = {"train": 0, "val": 0, "test": 0}
    subjects = {"train": set(), "val": set(), "test": set()}

    for edf_path in recordings:
        # Extract subject ID and determine the split (train/val/test)
        subject_name = edf_path.name.split("_")[0]
        subject_id = int(subject_name.replace("sub-", ""))
        split = get_split(subject_id)
        # Prepare the corresponding events file path
        events_path = edf_path.with_name(
            edf_path.name.replace("_eeg.edf", "_events.tsv")
        )

        if not events_path.exists():
            raise FileNotFoundError(events_path)

        # Prepare the output directory for the current split
        output_dir = output_root / split

        # command called by subprocess to run the preprocess_szcore_one script for each recording
        command = [
            sys.executable,
            "-m",
            "scripts.preprocess_szcore_one",
            "--edf",
            str(edf_path),
            "--output-dir",
            str(output_dir),
        ]

        print(f"{edf_path.name} -> {split}", flush=True)
        if execute:
            subprocess.run(command, check=True)

        counts[split] += 1
        subjects[split].add(subject_id)

    print("\nDataset distribution:")

    for split in counts:
        print(f"{split}: {counts[split]} recordings, {len(subjects[split])} subjects")

    # ensure patient splits are disjoint
    assert subjects["train"].isdisjoint(subjects["val"])
    assert subjects["train"].isdisjoint(subjects["test"])
    assert subjects["val"].isdisjoint(subjects["test"])
    print("\nPASS: No subject leakage between splits.")
    if not execute:
        print("DRY RUN: No files created.")
    else:
        print("PASS: All recordings processed.")


# parser and execute the script if run as a standalone program
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    preprocess_all(args.input_root, args.output_root, execute=args.execute)
