"""Create patient-independent CHB-MIT splits for CBraMod."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


# Patient-independent split, correcting the chb01/chb21 overlap of oriignal code.
TRAIN = set(range(1, 20))
VAL = {20, 22}
TEST = {23, 24}

SPLITS = {
    "train": TRAIN,
    "val": VAL,
    "test": TEST,
}


def getPatientId(path: Path) -> int:
    """Extract the patient ID from a CHB-MIT or BIDS filename."""

    # Accept both the filename and its parent directories
    text = str(path)

    # Original CHB-MIT naming, e.g. chb21_03.edf-0.pkl
    match = re.search(r"chb(\d{2})", text, re.IGNORECASE)

    if match:
        patient = int(match.group(1))
    else:
        # BIDS naming, e.g. sub-01_ses-02_...pkl.
        match = re.search(r"sub-(\d+)", text)

        if not match:
            raise ValueError(f"Cannot identify patient: {path}")

        patient = int(match.group(1))

    # chb21 and chb01 belong to the same person
    if patient == 21:
        patient = 1

    return patient


def getSplit(patient: int) -> str:
    """Find the split assigned to a patient."""

    for split, patients in SPLITS.items():
        if patient in patients:
            return split

    raise ValueError(f"Unknown patient ID: {patient}")


def prepareSplits(source: Path, output: Path):
    """Organise preprocessed windows without duplicating EEG data."""

    source = source.resolve()
    output = output.resolve()

    assert source.is_dir(), f"Missing input directory: {source}"

    if output == source or output.is_relative_to(source):
        raise ValueError("Output must be outside the input directory.")

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")

    files = sorted(source.rglob("*.pkl"))

    if not files:
        raise FileNotFoundError("No preprocessed .pkl windows found.")

    # Validate all assignments before writing anything
    assignments = []
    usedNames = set()
    subjectCounts = {split: set() for split in SPLITS}
    windowCounts = Counter()

    for file in files:
        patient = getPatientId(file)
        split = getSplit(patient)

        if file.name in usedNames:
            raise ValueError(f"Duplicate window filename: {file.name}")

        usedNames.add(file.name)
        assignments.append((file, patient, split))
        subjectCounts[split].add(patient)
        windowCounts[split] += 1

    # Verify all expected split subjects are represented
    for split, expected in SPLITS.items():
        missing = expected - subjectCounts[split]

        if missing:
            raise ValueError(f"Missing {split} patients: {sorted(missing)}")

    # Create output folders
    for split in SPLITS:
        (output / split).mkdir(parents=True, exist_ok=True)

    manifest = []

    for file, patient, split in assignments:
        destination = output / split / file.name

        # Create a symbolic link rather than copying the EEG data
        destination.symlink_to(file)

        manifest.append(
            {
                "filename": file.name,
                "patient_id": f"sub-{patient:02d}",
                "split": split,
                "source": str(file),
            }
        )

    # Save the exact assignments for reproducibility
    with open(output / "split_manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "patient_id", "split", "source"],
        )
        writer.writeheader()
        writer.writerows(manifest)

    with open(output / "split_subjects.json", "w") as f:
        json.dump(
            {
                split: [f"sub-{patient:02d}" for patient in sorted(patients)]
                for split, patients in SPLITS.items()
            },
            f,
            indent=4,
        )

    # Final patient-disjointness check
    assert TRAIN.isdisjoint(VAL)
    assert TRAIN.isdisjoint(TEST)
    assert VAL.isdisjoint(TEST)

    print("\nCHB-MIT data splits")
    for split in SPLITS:
        print(
            f"{split}: "
            f"{len(subjectCounts[split])} patients, "
            f"{windowCounts[split]} windows"
        )

    print("\nPASS: Patient-independent splits created.")
    print("Manifest:", output / "split_manifest.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    prepareSplits(args.input, args.output)
