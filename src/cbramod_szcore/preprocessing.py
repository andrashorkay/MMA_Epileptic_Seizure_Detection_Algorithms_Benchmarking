import numpy as np
from scipy.signal import resample
from .convention import SZCORE_CHANNELS, BIPOLAR_PAIRS


def preprocess_window(raw, start_seconds):
    """
    Convert one 10 second SzCORE EEG window into one CBraMod input.
    input: MNE Raw object containing 19 referential EEG channels, at 256 Hz.
    output: Numpy array of shape (16, 10, 200) containing bipolar EEG patches.
    """
    fs = raw.info["sfreq"]
    if fs != 256:
        raise ValueError(f"Expected 256 Hz sampling rate, got {fs} Hz.")

    # find the 10 second interval
    start = int(round(start_seconds * fs))
    stop = start + 10 * 256
    if start < 0 or stop > raw.n_times:
        raise ValueError("Window is outside the recordings.")

    # verify all channels are present
    missing = [ch for ch in SZCORE_CHANNELS if ch not in raw.ch_names]
    if missing:
        raise ValueError(f"Missing channels: {missing}")

    # read the EEG in the standard SzCORE channel order. Remember MNE returns signals in volts
    eeg = raw.get_data(picks=SZCORE_CHANNELS, start=start, stop=stop)

    # associate signals and electrodes
    signals = {
        name.removesuffix("-Avg").upper(): eeg[i]
        for i, name in enumerate(SZCORE_CHANNELS)
    }

    # Convert channels
    bipolar = np.stack(
        [signals[a.upper()] - signals[b.upper()] for a, b in BIPOLAR_PAIRS]
    )

    # convert to microvolts
    bipolar *= 1e6

    # downsample to 200 Hz
    bipolar = resample(bipolar, 2000, axis=-1)

    # Use CBraMod's scaling convention:
    bipolar /= 100.0

    # splitting 10 seconds into 10 1-second patches
    bipolar = bipolar.reshape(16, 10, 200)

    return bipolar.astype(np.float32)
