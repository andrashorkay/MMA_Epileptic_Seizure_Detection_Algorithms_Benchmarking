import numpy as np
import pandas as pd


def aggregate_predictions(onsets, probabilities, recording_seconds, stride_seconds=1):
    """
    Convert overlapping 10-second window predictions
    into second-level predictions using five methods.

    Assumes a window duration of 10 seconds and input predictions
    generated with a stride of 1 second. Larger strides are reconstructed
    by selecting the corresponding subset of windows.
    """

    onsets = np.asarray(onsets)
    probabilities = np.asarray(probabilities)

    window_seconds = 10
    if not isinstance(stride_seconds, (int, np.integer)):
        raise ValueError("Stride must be an integer.")

    if not 1 <= stride_seconds <= window_seconds:
        raise ValueError("Stride must be between 1 and 10 seconds.")

    # Verify that the input contains all complete stride-1 windows
    expected_onsets = np.arange(recording_seconds - window_seconds + 1)
    if not np.array_equal(onsets, expected_onsets):
        raise ValueError("Unexpected window onsets.")

    if probabilities.shape != onsets.shape:
        raise ValueError("Inconsistent prediction dimensions.")
    if not np.all(
        np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)
    ):
        raise ValueError("Invalid probabilities.")

    # Initialise second-level prediction arrays
    # NaN represents seconds without an assigned prediction
    baseline = np.full(recording_seconds, np.nan)
    last = np.full(recording_seconds, np.nan)
    centre = np.full(recording_seconds, np.nan)

    # Accumulate probability sums and counts for mean aggregation
    sums = np.zeros(recording_seconds)
    counts = np.zeros(recording_seconds, dtype=int)
    maximum = np.full(recording_seconds, -np.inf)

    for onset, probability in zip(onsets, probabilities):
        start = int(onset)
        end = start + window_seconds

        # Original non-overlapping baseline
        # Remains independent of the selected stride
        if start % window_seconds == 0:
            baseline[start:end] = probability

        # Select only windows corresponding to the desired stride
        if start % stride_seconds != 0:
            continue

        # Last-second aggregation
        # Assign the window probability to its final second and extend
        # forwards by the selected stride to cover intermediate seconds
        last_start = end - 1
        last_end = min(last_start + stride_seconds, recording_seconds)
        last[last_start:last_end] = probability

        # Central-second aggregation
        # Assign the probability to a stride-length interval around
        # the window centre, respecting the recording boundaries
        centre_second = start + window_seconds // 2
        centre_start = max(0, centre_second - stride_seconds // 2)
        centre_end = min(
            recording_seconds, centre_second + stride_seconds - stride_seconds // 2
        )
        centre[centre_start:centre_end] = probability

        # Mean aggregation
        # Accumulate probabilities from all windows covering each second
        sums[start:end] += probability
        counts[start:end] += 1

        # Maximum aggregation
        # Retain the highest probability among windows covering each second
        maximum[start:end] = np.maximum(maximum[start:end], probability)

    # Divide by the number of contributing windows at each second.
    # Seconds without contributing windows remain undefined (NaN).
    mean = np.full(recording_seconds, np.nan)
    np.divide(sums, counts, out=mean, where=counts > 0)
    maximum[counts == 0] = np.nan

    return pd.DataFrame(
        {
            "second": np.arange(recording_seconds),
            "baseline": baseline,
            "last": last,
            "centre": centre,
            "mean": mean,
            "maximum": maximum,
        }
    )
