import argparse
from pathlib import Path

import numpy as np
import pyedflib

from scripts.eeg_montage import prepare_edf_channels, read_edf_bipolar
from scripts.inference_szcore_one import load_model
from scripts.preprocess_szcore_one import (
    CHANNELS,
    FS,
    SAMPLES_PER_WINDOW,
    load_seizures,
)
from scripts.sliding_window_inference import sliding_window_inference


def main(root, weights, datasets, device):
    """
    Verify CBraMod compatibility across SzCORE datasets.
    """
    model = load_model(weights, device=device)

    for dataset in datasets:
        print(f"\n=== {dataset.upper()} ===")
        # select the first EEG file in the dataset directory
        edf_path = next(iter(sorted((root / dataset).rglob("*_eeg.edf"))))
        # locate the corresponding annotations
        events_path = edf_path.with_name(
            edf_path.name.replace("_eeg.edf", "_events.tsv")
        )

        print("Recording:", edf_path.name)
        if events_path.exists():
            # Load seizure intervals from the events file
            seizures = load_seizures(events_path)
            print("Seizure intervals:", seizures)

        elif dataset == "dianalund":
            # dianlund was missing annotations on the rcp.
            print("No reference annotations. Inference only.")

        else:
            raise FileNotFoundError(events_path)

        with pyedflib.EdfReader(str(edf_path)) as edf:
            # Prepare EEG data for inference
            indices, labels, total_samples = prepare_edf_channels(edf, CHANNELS, FS)

            print("Recording duration:", total_samples / FS)
            print("Required input channels:", len(indices))

            # Read only the first 30 seconds
            eeg = read_edf_bipolar(edf, indices, labels, CHANNELS, start=0, n=30 * FS)

            # Verify individual training-window extraction
            window = read_edf_bipolar(
                edf, indices, labels, CHANNELS, start=0, n=SAMPLES_PER_WINDOW
            )

        # make sure the EEG data and training window have the expected shapes
        assert eeg.shape == (len(CHANNELS), 30 * FS)
        assert window.shape == (len(CHANNELS), SAMPLES_PER_WINDOW)
        np.testing.assert_array_equal(window, eeg[:, :SAMPLES_PER_WINDOW])

        print("Converted EEG shape:", eeg.shape)
        print("Training window shape:", window.shape)

        # Verify sliding-window inference on the first 30 seconds of EEG
        onsets, probabilities = sliding_window_inference(
            model, eeg, fs=FS, window_seconds=10, stride_seconds=10, batch_size=64
        )
        assert len(probabilities) == 3
        assert np.isfinite(probabilities).all()
        assert np.all((probabilities >= 0) & (probabilities <= 1))

        print("Prediction onsets:", onsets)
        print("Prediction scores:", probabilities)
        print(f"PASS: {dataset} compatibility.")

    print("\nPASS: All additional datasets.")


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Verify CBraMod compatibility across SzCORE datasets."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    main(
        root=args.dataset_root,
        weights=args.weights,
        datasets=args.datasets,
        device=args.device,
    )
