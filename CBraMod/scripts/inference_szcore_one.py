import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyedflib
import torch

from models.model_for_chb import Model
from scripts.eeg_montage import prepare_edf_channels, read_edf_bipolar
from scripts.preprocess_szcore_one import CHANNELS, FS, load_seizures
from scripts.sliding_window_inference import sliding_window_inference


def load_recording(edf_path):
    """
    Load a SzCORE recording and convert it to the bipolar montage required by CBraMod.
    Returns EEG in microvolts with shape (16, n_samples).
    """

    with pyedflib.EdfReader(str(edf_path)) as edf:
        indices, labels, total_samples = prepare_edf_channels(edf, CHANNELS, FS)
        eeg = read_edf_bipolar(edf, indices, labels, CHANNELS, start=0, n=total_samples)

    return eeg


def load_model(weights_path, device):
    """Initialise CBraMod and load the fine-tuned model weights."""

    # Reconstruct the model architecture used during fine-tuning.
    # Foundation weights are not loaded separately because the fine-tuned
    # checkpoint contains the complete model state.
    params = SimpleNamespace(
        cuda=0,
        dropout=0.1,
        classifier="all_patch_reps",
        use_pretrained_weights=False,
        frozen=False,
    )
    model = Model(params)

    # Load the checkpoint on the CPU before transferring to the selected device
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)

    # Disable training-specific behaviour such as dropout during inference
    model.eval()

    return model


def inference_recording(
    edf_path, weights_path, output_dir, stride_seconds=1, batch_size=64, device="cpu"
):
    """Generate and save window-level seizure probabilities for a single recording."""

    events_path = edf_path.with_name(edf_path.name.replace("_eeg.edf", "_events.tsv"))

    # Reference annotations are loaded for diagnostic purposes only
    seizures = load_seizures(events_path)
    eeg = load_recording(edf_path)

    recording_duration = eeg.shape[1] / FS

    print("Recording:", edf_path.name)
    print("EEG shape:", eeg.shape)
    print("Recording duration:", recording_duration)
    print("Seizure intervals:", seizures)
    print("Stride:", stride_seconds)
    print("Device:", device)

    model = load_model(weights_path, device)

    # Perform batched inference on 10-second windows with a configurable stride.
    # A stride smaller than 10 seconds produces overlapping windows.
    onsets, probabilities = sliding_window_inference(
        model,
        eeg,
        fs=FS,
        window_seconds=10,
        stride_seconds=stride_seconds,
        batch_size=batch_size,
    )

    if len(onsets) == 0:
        raise ValueError("Recording contains no complete windows.")

    # Verify that the model produces valid seizure probabilities
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))

    # Store unthresholded window-level probabilities to allow subsequent
    # temporal aggregation and threshold optimisation without repeating inference
    df = pd.DataFrame(
        {
            "onset": onsets,
            "duration": 10,
            "seizure_probability": probabilities,
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / (
        f"{edf_path.stem}_stride-{stride_seconds}_predictions.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nNumber of windows:", len(df))
    print("Minimum probability:", probabilities.min())
    print("Maximum probability:", probabilities.max())
    print("Mean probability:", probabilities.mean())
    print("Predictions saved to:", output_path)

    print("\nPASS: Recording inference completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--edf", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    inference_recording(
        edf_path=args.edf,
        weights_path=args.weights,
        output_dir=args.output_dir,
        stride_seconds=args.stride,
        batch_size=args.batch_size,
        device=args.device,
    )
