import argparse
import multiprocessing as mp
import os
import pickle

import numpy as np
from tqdm import tqdm

# dump chb23 and chb24 to test, ch21 and chb22 to val, and the rest to train
# Retain the original CBraMod partitions for the reproduction experiment.
# Note that chb01 and chb21 correspond to the same patient.
test_pats = ["chb23", "chb24"]
val_pats = ["chb21", "chb22"]
train_pats = [
    "chb01",
    "chb02",
    "chb03",
    "chb04",
    "chb05",
    "chb06",
    "chb07",
    "chb08",
    "chb09",
    "chb10",
    "chb11",
    "chb12",
    "chb13",
    "chb14",
    "chb15",
    "chb16",
    "chb17",
    "chb18",
    "chb19",
    "chb20",
]
# Original CBraMod bipolar montage and channel ordering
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
SAMPLING_RATE = 256


def sub_to_segments(root, folder, out_folder):
    """Segment recordings using the original CBraMod preprocessing methodology."""
    print(f"Processing {folder}...")
    # each recording
    for f in tqdm(os.listdir(os.path.join(root, folder))):
        print(f"Processing {folder}/{f}...")
        record = pickle.load(open(os.path.join(root, folder, f), "rb"))
        signal = []
        # Extract the required bipolar channels in the expected model input order
        for channel in channels:
            if channel in record:
                signal.append(record[channel])
            else:
                raise ValueError(f"Channel {channel} not found in record {record}")
        signal = np.array(signal)

        # Seizure boundaries are expressed as sample indices
        if "times" in record["metadata"]:
            seizure_times = record["metadata"]["times"]
        else:
            seizure_times = []

        # split the signal into segments on the second dimension by SAMPLING_RATE * 10 seconds
        for i in range(0, signal.shape[1], SAMPLING_RATE * 10):
            segment = signal[:, i : i + 10 * SAMPLING_RATE]
            if segment.shape[1] == 10 * SAMPLING_RATE:
                # judge whether the segment contains seizures
                label = 0

                # Retain the original boundary-based labelling criterion.
                # A window is positive if a seizure onset or offset lies
                # strictly within its boundaries. This can miss windows
                # that are entirely contained within a seizure.
                for seizure_time in seizure_times:
                    if (
                        i < seizure_time[0] < i + 10 * SAMPLING_RATE
                        or i < seizure_time[1] < i + 10 * SAMPLING_RATE
                    ):
                        label = 1
                        break

                # save the segment
                pickle.dump(
                    {"X": segment, "y": label},
                    open(
                        os.path.join(out_folder, f"{f.split('.')[0]}-{i}.pkl"),
                        "wb",
                    ),
                )

        # Original temporal augmentation: generate additional seizure windows
        # with a 5-second stride, starting one second before seizure onset.
        # Unlike our adapted augmentation experiment, this procedure is
        # applied to all dataset partitions, including validation and test.
        for idx, seizure_time in enumerate(seizure_times):
            for i in range(
                max(0, seizure_time[0] - SAMPLING_RATE),
                min(seizure_time[1] + SAMPLING_RATE, signal.shape[1]),
                5 * SAMPLING_RATE,
            ):
                segment = signal[:, i : i + 10 * SAMPLING_RATE]
                # Retain the original unconditional positive labelling
                # without checking window length or actual seizure overlap
                label = 1
                # save the segment
                pickle.dump(
                    {"X": segment, "y": label},
                    open(
                        os.path.join(
                            out_folder, f"{f.split('.')[0]}-s-{idx}-add-{i}.pkl"
                        ),
                        "wb",
                    ),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Original CBraMod preprocessing: segmentation."
    )

    # Explicit input and output paths replace the original hard-coded directories
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    root = args.input_root
    out = args.output_root

    os.makedirs(out, exist_ok=True)

    # Assign recordings to the original CBraMod partitions.
    folders = os.listdir(root)
    out_folders = []
    for folder in folders:
        if folder in test_pats:
            out_folder = os.path.join(out, "test")
        elif folder in val_pats:
            out_folder = os.path.join(out, "val")
        else:
            out_folder = os.path.join(out, "train")
        os.makedirs(out_folder, exist_ok=True)
        out_folders.append(out_folder)

    # Process recordings in parallel.
    with mp.Pool(4) as pool:
        res = pool.starmap(
            sub_to_segments,
            [
                (root, folder, out_folder)
                for folder, out_folder in zip(folders, out_folders)
            ],
        )
