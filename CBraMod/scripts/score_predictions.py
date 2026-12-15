import numpy as np
from timescoring import scoring
from timescoring.annotations import Annotation

# Event scoring parameters matching the official SzCORE defaults
EVENT_PARAMETERS = scoring.EventScoring.Parameters(
    toleranceStart=30,  # Tolerance before seizure onset (s)
    toleranceEnd=60,  # Tolerance after seizure end (s)
    minOverlap=0,  # Minimum required relative event overlap
    maxEventDuration=300,  # Maximum event duration before splitting (s)
    minDurationBetweenEvents=90,  # Minimum separation before merging events (s)
)


def score_predictions(probabilities, seizures, threshold=0.5):
    """
    Evaluate second-level seizure probabilities using
    the official SzCORE scoring methodology.

    Parameters
    ----------
    probabilities : np.ndarray
        One seizure probability per second.
    seizures : list of tuples
        Reference seizure intervals (start, end) in seconds.
    threshold : float
        Classification threshold.

    Returns
    -------
    dict
        Sample-based and event-based evaluation metrics, underlying
        classification counts and recording duration.
    """
    # sanity checks
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("Expected a non-empty 1D probability array.")
    if not 0 < threshold <= 1:
        raise ValueError("Threshold must be in (0, 1].")

    # Allow undefined predictions (NaN), but validate all remaining probabilities
    valid = probabilities[~np.isnan(probabilities)]
    if not np.all(np.isfinite(valid) & (valid >= 0) & (valid <= 1)):
        raise ValueError("Invalid probabilities.")

    recording_seconds = len(probabilities)

    # Undefined boundary predictions are treated as background
    probabilities = np.nan_to_num(probabilities, nan=0.0)

    # Apply the same strict threshold convention used for annotation export
    predicted_mask = probabilities > threshold

    # Discretise reference seizure intervals at 1 Hz, using integer
    # truncation to match the official SzCORE annotation conversion
    reference_mask = np.zeros(recording_seconds, dtype=bool)
    for start, end in seizures:
        reference_mask[int(start) : int(end)] = True

    # Construct reference and predicted annotations at 1 Hz
    ref = Annotation(reference_mask, 1)
    hyp = Annotation(predicted_mask.tolist(), 1)

    # Evaluate individual seconds and complete seizure events separately
    sample_scores = scoring.SampleScoring(ref, hyp)
    event_scores = scoring.EventScoring(ref, hyp, EVENT_PARAMETERS)

    # Return both metrics and counts to support subsequent patient-level
    # aggregation across recordings without averaging recording-level scores
    return {
        # Sample-based metrics
        "sample_sensitivity": sample_scores.sensitivity,
        "sample_precision": sample_scores.precision,
        "sample_f1": sample_scores.f1,
        # Event-based metrics
        "event_sensitivity": event_scores.sensitivity,
        "event_precision": event_scores.precision,
        "event_f1": event_scores.f1,
        "false_alarms_per_day": event_scores.fpRate,
        # Sample-based counts
        "sample_tp": sample_scores.tp,
        "sample_fp": sample_scores.fp,
        "sample_fn": sample_scores.refTrue - sample_scores.tp,
        # Event-based counts
        "event_tp": event_scores.tp,
        "event_fp": event_scores.fp,
        "event_fn": event_scores.refTrue - event_scores.tp,
        # Recording information
        "recording_seconds": recording_seconds,
    }
