import numpy as np
import pyedflib


# --------------------------------------------------
# 1. Recording information
# --------------------------------------------------

path = "../data/raw/chbmit/chb01/chb01_03.edf"

fs = 256
window_seconds = 10
samples_per_window = fs * window_seconds

# Seizure annotations from chb01-summary.txt
seizure_start = 2996
seizure_end = 3036

# 16 bipolar channels expected by CBraMod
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


# --------------------------------------------------
# 2. Open EDF and select channels
# --------------------------------------------------

with pyedflib.EdfReader(path) as edf:
    labels = edf.getSignalLabels()

    # Select first occurrence when channels are duplicated
    indices = [labels.index(ch) for ch in channels]

    print("Selected channel indices:", indices)

    assert len(indices) == 16

    for idx in indices:
        assert edf.getSampleFrequency(idx) == fs

    # --------------------------------------------------
    # 3. Test one 10-second window
    # --------------------------------------------------

    window_start = 2990
    window_end = 3000

    start_sample = window_start * fs

    X = np.stack(
        [
            edf.readSignal(idx, start=start_sample, n=samples_per_window)
            for idx in indices
        ]
    )

    print("\nSingle-window test:")
    print("Shape:", X.shape)
    print("Finite values:", np.isfinite(X).all())

    assert X.shape == (16, 2560)
    assert np.isfinite(X).all()

    print("PASS: EEG window extracted successfully.")

    # --------------------------------------------------
    # 4. Validate seizure label
    # --------------------------------------------------

    overlap = max(0, min(window_end, seizure_end) - max(window_start, seizure_start))

    y = int(overlap > 0)

    print("\nSeizure label test:")
    print("Seizure overlap:", overlap, "seconds")
    print("Window label:", y)

    assert overlap == 4
    assert y == 1

    print("PASS: Seizure label validated.")

    # --------------------------------------------------
    # 5. Process all 10-second windows
    # --------------------------------------------------

    total_samples = int(edf.getNSamples()[indices[0]])
    n_windows = total_samples // samples_per_window

    window_labels = []

    for i in range(n_windows):
        start_sample = i * samples_per_window

        start_time = i * window_seconds
        end_time = start_time + window_seconds

        # Extract 16 bipolar channels
        X_window = np.stack(
            [
                edf.readSignal(idx, start=start_sample, n=samples_per_window)
                for idx in indices
            ]
        )

        assert X_window.shape == (16, 2560)
        assert np.isfinite(X_window).all()

        # Calculate seizure overlap
        overlap = max(0, min(end_time, seizure_end) - max(start_time, seizure_start))

        label = int(overlap > 0)

        window_labels.append(label)


# --------------------------------------------------
# 6. Validate all labels
# --------------------------------------------------

window_labels = np.array(window_labels)

print("\nFull recording results:")
print("Total windows:", len(window_labels))
print("Seizure windows:", np.sum(window_labels == 1))
print("Non-seizure windows:", np.sum(window_labels == 0))
print("Positive window indices:", np.where(window_labels == 1)[0])

assert len(window_labels) == 360
assert np.sum(window_labels == 1) == 5
assert np.sum(window_labels == 0) == 355

np.testing.assert_array_equal(
    np.where(window_labels == 1)[0], [299, 300, 301, 302, 303]
)

print("\nPASS: All windows extracted and labelled correctly.")
import pickle
from pathlib import Path

# Save the previously extracted 2990–3000 s window
output_dir = Path("data/chbmit_smoke/train")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "chb01_03_window_0299.pkl"

with open(output_file, "wb") as f:
    pickle.dump({"X": X, "y": y}, f, protocol=pickle.HIGHEST_PROTOCOL)

# Load the file again to verify its contents
with open(output_file, "rb") as f:
    sample = pickle.load(f)

assert sample["X"].shape == (16, 2560)
assert sample["y"] == 1

np.testing.assert_array_equal(sample["X"], X)

print("Saved file:", output_file)
print("EEG shape:", sample["X"].shape)
print("Seizure label:", sample["y"])
print("PASS: CBraMod pickle file saved and validated.")
