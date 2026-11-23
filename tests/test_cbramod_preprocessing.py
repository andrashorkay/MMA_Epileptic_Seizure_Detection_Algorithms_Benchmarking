import numpy as np
import mne

from src.cbramod_szcore.preprocessing import preprocess_window
from src.cbramod_szcore.convention import SZCORE_CHANNELS


# Generate 10 seconds of synthetic EEG.
rng = np.random.default_rng(42)

data = rng.normal(
    scale=30e-6,
    size=(19, 2560),
)

# Apply a common-average reference.
data -= data.mean(axis=0, keepdims=True)

info = mne.create_info(
    ch_names=SZCORE_CHANNELS,
    sfreq=256,
    ch_types="eeg",
)

raw = mne.io.RawArray(data, info, verbose=False)

# Apply our preprocessing.
x = preprocess_window(raw, start_seconds=0)

print("Output shape:", x.shape)
print("Minimum:", x.min())
print("Maximum:", x.max())

assert x.shape == (16, 10, 200)
assert np.isfinite(x).all()

# Verify the first bipolar derivation numerically.
# It must equal Fp1-Avg minus F7-Avg.
from scipy.signal import resample

expected = resample(
    (data[0] - data[5]) * 1e6 / 100,
    2000,
)

assert np.allclose(
    x[0].reshape(-1),
    expected,
    atol=1e-5,
)

print("PASS: SzCORE to CBraMod preprocessing works.")
