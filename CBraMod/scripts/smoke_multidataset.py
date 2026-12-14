from pathlib import Path

import numpy as np
import pyedflib

from scripts.preprocess_szcore_one import (
    CHANNELS,
    FS,
    SAMPLES_PER_WINDOW,
    load_seizures,
)

from scripts.eeg_montage import (
    prepare_edf_channels,
    read_edf_bipolar,
)

from scripts.inference_szcore_one import load_model
from scripts.sliding_window_inference import sliding_window_inference


ROOT = Path("/mnt/course-cs-433/shared-ro/szcore/bids")

WEIGHTS = Path(
    "/mnt/home/seizure-benchmark/experiments/"
    "cbramod_chbmit_run01/"
    "epoch19_acc_0.58757_pr_0.33552_roc_0.84132.pth"
)

DATASETS = ["dianalund", "seizeit", "tuh"]

model = load_model(WEIGHTS, device="cuda:0")


for dataset in DATASETS:
    print(f"\n=== {dataset.upper()} ===")

    edf_path = next((ROOT / dataset).rglob("*_eeg.edf"))

    events_path = edf_path.with_name(edf_path.name.replace("_eeg.edf", "_events.tsv"))

    print("Recording:", edf_path.name)
    if events_path.exists():
        seizures = load_seizures(events_path)
        print("Seizure intervals:", seizures)

    elif dataset == "dianalund":
        print("No reference annotations. Inference only.")

    else:
        raise FileNotFoundError(events_path)

    with pyedflib.EdfReader(str(edf_path)) as edf:
        indices, labels, total_samples = prepare_edf_channels(edf, CHANNELS, FS)

        print("Recording duration:", total_samples / FS)
        print("Required input channels:", len(indices))

        # Read only the first 30 seconds.
        eeg = read_edf_bipolar(
            edf,
            indices,
            labels,
            CHANNELS,
            start=0,
            n=30 * FS,
        )

        # Verify individual training-window extraction.
        window = read_edf_bipolar(
            edf,
            indices,
            labels,
            CHANNELS,
            start=0,
            n=SAMPLES_PER_WINDOW,
        )

    assert eeg.shape == (16, 30 * FS)
    assert window.shape == (16, 2560)

    np.testing.assert_array_equal(
        window,
        eeg[:, :SAMPLES_PER_WINDOW],
    )

    print("Converted EEG shape:", eeg.shape)
    print("Training window shape:", window.shape)

    onsets, probabilities = sliding_window_inference(
        model,
        eeg,
        fs=FS,
        window_seconds=10,
        stride_seconds=10,
        batch_size=64,
    )

    assert len(probabilities) == 3
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))

    print("Prediction onsets:", onsets)
    print("Prediction scores:", probabilities)

    print(f"PASS: {dataset} compatibility.")


print("\nPASS: All additional datasets.")
