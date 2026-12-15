import numpy as np

# Map legacy temporal electrode names to their newer equivalents
ELECTRODE_ALIASES = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}


def normalise_channel(label):
    """Standardise channel names across EEG datasets."""
    parts = label.strip().upper().split("-")
    parts = [ELECTRODE_ALIASES.get(part.strip(), part.strip()) for part in parts]
    return "-".join(parts)


def convert_to_bipolar(eeg, channel_names, target_channels):
    """
    Select or construct the required bipolar EEG channels.

    Parameters
    ----------
    eeg : np.ndarray
        EEG signals of shape (n_channels, n_samples).
    channel_names : list
        Names of the available EEG channels.
    target_channels : list
        Required bipolar channels in the desired order.

    Returns
    -------
    np.ndarray
        Bipolar EEG signals in the required channel order.
    """

    eeg = np.asarray(eeg, dtype=np.float64)
    if eeg.ndim != 2:
        raise ValueError("EEG must be a two-dimensional array.")
    if eeg.shape[0] != len(channel_names):
        raise ValueError("Channel names and EEG shape do not match.")

    names = [normalise_channel(name) for name in channel_names]
    targets = [normalise_channel(name) for name in target_channels]

    if len(names) != len(set(names)):
        raise ValueError("Duplicate standardised channel names.")

    channel_indices = {name: i for i, name in enumerate(names)}

    # Case 1: required bipolar channels already exist
    # Select and reorder the existing signals without modifying their values
    if all(name in channel_indices for name in targets):
        indices = [channel_indices[name] for name in targets]
        return eeg[indices]

    # Case 2: construct bipolar channels from average reference
    bipolar_signals = []

    for channel in targets:
        electrode_a, electrode_b = channel.split("-")
        reference_a = f"{electrode_a}-AVG"
        reference_b = f"{electrode_b}-AVG"

        if reference_a not in channel_indices or reference_b not in channel_indices:
            raise ValueError(
                f"Cannot construct bipolar channel {channel}: "
                f"required {reference_a} and {reference_b}."
            )

        signal_a = eeg[channel_indices[reference_a]]
        signal_b = eeg[channel_indices[reference_b]]

        # Subtract the two signals to cancel their common average reference
        # and obtain the potential difference between the electrodes
        # V_a - V_b = (V_a - V_avg) - (V_b - V_avg)
        bipolar_signals.append(signal_a - signal_b)

    return np.stack(bipolar_signals, axis=0)


def prepare_edf_channels(edf, target_channels, fs):
    """
    Identify and validate the EDF channels required to
    construct the target bipolar montage.
    """
    labels = [normalise_channel(label) for label in edf.getSignalLabels()]
    targets = [normalise_channel(channel) for channel in target_channels]

    if all(channel in labels for channel in targets):
        # Existing bipolar montage
        required = targets

    else:
        # Average-reference montage
        # Identify all required electrodes, removing duplicates while
        # preserving their order
        required = list(
            dict.fromkeys(
                f"{electrode}-AVG"
                for channel in targets
                for electrode in channel.split("-")
            )
        )

    missing = [channel for channel in required if channel not in labels]
    if missing:
        raise ValueError(f"Missing channels: {missing}")

    duplicates = [channel for channel in required if labels.count(channel) > 1]
    if duplicates:
        raise ValueError(f"Duplicate channels: {duplicates}")

    indices = [labels.index(channel) for channel in required]

    # Verify that all required signals have the expected sampling
    # frequency and physical units before reading the EEG data
    for idx in indices:
        if edf.getSampleFrequency(idx) != fs:
            raise ValueError("Unexpected sampling frequency.")
        if edf.getPhysicalDimension(idx) != "uV":
            raise ValueError("Unexpected physical unit.")

    # Ensure that all required channels contain the same number of samples
    sample_counts = edf.getNSamples()
    if len({int(sample_counts[idx]) for idx in indices}) != 1:
        raise ValueError("Inconsistent signal lengths.")

    total_samples = int(sample_counts[indices[0]])
    return indices, required, total_samples


def read_edf_bipolar(edf, indices, labels, target_channels, start, n):
    """
    Read an EEG segment and return the required
    bipolar montage.
    """

    # Read only the required channels and requested sample interval
    eeg = np.stack([edf.readSignal(idx, start=start, n=n) for idx in indices])

    bipolar = convert_to_bipolar(eeg, labels, target_channels)

    # Verify the dimensions and numerical validity of the converted signals
    if bipolar.shape != (len(target_channels), n):
        raise ValueError(f"Unexpected shape: {bipolar.shape}")
    if not np.isfinite(bipolar).all():
        raise ValueError("Non-finite EEG values detected.")

    return bipolar
