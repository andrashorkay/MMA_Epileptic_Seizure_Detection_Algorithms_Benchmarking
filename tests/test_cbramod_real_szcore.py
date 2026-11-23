import numpy as np
import mne
from scipy.signal import resample

from src.cbramod_szcore.preprocessing import preprocess_window
from src.cbramod_szcore.convention import SZCORE_CHANNELS


EDF = "data/raw/siena/siena_sample.edf"

# Independent reference mapping, in CBraMod channel order.
EXPECTED_PAIRS = [
    ("Fp1", "F7"),
    ("F7", "T3"),
    ("T3", "T5"),
    ("T5", "O1"),
    ("Fp2", "F8"),
    ("F8", "T4"),
    ("T4", "T6"),
    ("T6", "O2"),
    ("Fp1", "F3"),
    ("F3", "C3"),
    ("C3", "P3"),
    ("P3", "O1"),
    ("Fp2", "F4"),
    ("F4", "C4"),
    ("C4", "P4"),
    ("P4", "O2"),
]


def main():
    raw = mne.io.read_raw_edf(EDF, preload=False, verbose=False)

    print("Sampling rate:", raw.info["sfreq"])
    print("Channels:", raw.ch_names)
    print("Duration:", raw.n_times / raw.info["sfreq"])

    assert raw.info["sfreq"] == 256

    missing = set(SZCORE_CHANNELS) - set(raw.ch_names)
    assert not missing, f"Missing channels: {missing}"

    # Check beginning, middle and last complete window.
    duration = raw.n_times / 256
    starts = [0, duration / 2, duration - 10]

    for start in starts:
        # Align window starts with the sample grid.
        start = int(start * 256) / 256

        x = preprocess_window(raw, start)

        assert x.shape == (16, 10, 200)
        assert np.isfinite(x).all()

        # Independently reconstruct the 16 bipolar signals
        # from the original EDF to check amplitude and polarity.
        first = round(start * 256)

        eeg = raw.get_data(
            picks=SZCORE_CHANNELS,
            start=first,
            stop=first + 2560,
        )

        signals = {
            name.removesuffix("-Avg").upper(): eeg[i]
            for i, name in enumerate(SZCORE_CHANNELS)
        }

        expected = np.stack(
            [signals[a.upper()] - signals[b.upper()] for a, b in EXPECTED_PAIRS]
        )
        # Volts -> microvolts / 100, then resample.
        expected = resample(
            expected * 1e6 / 100,
            2000,
            axis=-1,
        ).reshape(16, 10, 200)

        np.testing.assert_allclose(x, expected, rtol=1e-5, atol=1e-5)

        print(f"PASS: window starting at {start:.2f} s")
        print(f"  Shape: {x.shape}")
        print(f"  RMS: {np.sqrt(np.mean(x**2)):.5f}")
        print(f"  Range: {x.min():.5f} to {x.max():.5f}")

    raw.close()

    print("PASS: Real SzCORE preprocessing validated.")


if __name__ == "__main__":
    main()
