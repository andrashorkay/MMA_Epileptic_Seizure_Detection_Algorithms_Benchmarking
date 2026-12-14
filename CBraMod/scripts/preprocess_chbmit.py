import argparse
import subprocess
import sys
from pathlib import Path

from chbmit_splits import get_split


def preprocess_all(input_root, output_root, execute=False):

    recordings = sorted(input_root.glob("chb*/*.edf"))

    if not recordings:
        raise FileNotFoundError(f"No CHB-MIT recordings found in {input_root}")

    script = Path(__file__).with_name("preprocess_chbmit_one.py")

    counts = {"train": 0, "val": 0, "test": 0}

    for edf_path in recordings:
        # Identify the subject from its parent directory
        subject_name = edf_path.parent.name
        subject_id = int(subject_name.replace("chb", ""))

        # Determine the patient-independent split
        split = get_split(subject_id)

        # Check that the corresponding annotations exist
        summary_path = edf_path.parent / f"{subject_name}-summary.txt"

        if not summary_path.exists():
            raise FileNotFoundError(summary_path)

        output_dir = output_root / split

        command = [
            sys.executable,
            str(script),
            "--edf",
            str(edf_path),
            "--output-dir",
            str(output_dir),
        ]

        print(f"{edf_path.name} -> {split}", flush=True)

        if execute:
            subprocess.run(command, check=True)

        counts[split] += 1

    print("\nRecording distribution:")

    for split, count in counts.items():
        print(f"{split}: {count} recordings")

    if not execute:
        print("\nDRY RUN: No files were created.")
    else:
        print("\nPASS: All recordings processed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input-root", type=Path, default=Path("../data/raw/chbmit"))

    parser.add_argument("--output-root", type=Path, default=Path("data/chbmit_split"))

    parser.add_argument(
        "--execute", action="store_true", help="Actually preprocess the recordings"
    )

    args = parser.parse_args()

    preprocess_all(args.input_root, args.output_root, execute=args.execute)
