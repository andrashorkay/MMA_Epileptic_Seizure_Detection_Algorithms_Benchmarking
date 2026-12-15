import numpy as np
import torch
from scipy.signal import resample


def sliding_window_inference(
    model, eeg, fs=256, window_seconds=10, stride_seconds=1, batch_size=64
):
    """
    Perform sliding-window inference using a trained CBraMod model.

    Parameters
    ----------
    model : torch.nn.Module
        Fine-tuned CBraMod model.
    eeg : np.ndarray
        EEG data in microvolts, shape (16, n_samples).
    fs : int
        Original sampling frequency in Hz.
    window_seconds : int
        Window duration in seconds.
    stride_seconds : int
        Temporal distance between consecutive windows.
    batch_size : int
        Number of windows processed simultaneously.

    Returns
    -------
    onsets : np.ndarray
        Window onset times in seconds, shape (n_windows,).
    probabilities : np.ndarray
        Predicted seizure probabilities, shape (n_windows,).
    """

    if eeg.ndim != 2 or eeg.shape[0] != 16:
        raise ValueError("Expected EEG shape (16, n_samples).")
    if window_seconds != 10:
        raise ValueError("This CBraMod model requires 10-second windows.")
    if fs <= 0 or stride_seconds <= 0 or batch_size <= 0:
        raise ValueError("Sampling frequency, stride and batch size must be positive.")

    # Compute the number of samples per window and stride
    window_samples = int(window_seconds * fs)
    stride_samples = int(stride_seconds * fs)
    if stride_samples < 1:
        raise ValueError("Stride must be at least one EEG sample.")

    n_samples = eeg.shape[1]
    # Determine the valid range of window start indices
    range_end = n_samples - window_samples
    starts = np.arange(0, range_end + 1, stride_samples, dtype=np.int64)
    probabilities = np.empty(len(starts), dtype=np.float32)
    # Use the same device as the model parameters
    device = next(model.parameters()).device
    # Set the model to evaluation mode
    model.eval()

    with torch.inference_mode():
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i : i + batch_size]

            # Extract EEG windows at the original sampling rate (fs)
            windows = np.stack(
                [eeg[:, start : start + window_samples] for start in batch_starts]
            )

            # Resample each window independently to 200 Hz
            windows = resample(windows, 2000, axis=-1)

            # Apply the CBraMod preprocessing
            windows = windows.reshape(-1, 16, 10, 200)
            windows = windows / 100
            x = torch.from_numpy(windows).float().to(device)

            # Model inference
            logits = model(x)
            scores = torch.sigmoid(logits)
            probabilities[i : i + len(batch_starts)] = scores.reshape(-1).cpu().numpy()

    onsets = starts / fs

    return onsets, probabilities
