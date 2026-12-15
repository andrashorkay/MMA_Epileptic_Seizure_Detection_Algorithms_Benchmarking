"""load annotations from the NICU dataset https://zenodo.org/records/4940267 to an Annotations object."""

from pathlib import Path

import pandas as pd
import pyedflib

from ..annotations import Annotation, Annotations, EventType, SeizureType


# Preserve the annotations of each expert independently
ANNOTATION_FILES = {
    "A": "annotations_2017_A_fixed.csv",
    "B": "annotations_2017_B.csv",
    "C": "annotations_2017_C.csv",
}


def _loadSeizures(edfFile: str, expert: str, duration: float) -> list[tuple]:
    """Load seizures from a NICU annotation CSV file.

    Args:
        edfFile (str): full path to the EDF for which annotations should be extracted.
        expert (str): annotation expert (A, B, or C).
        duration (float): duration of the EDF recording in seconds.

    Returns:
        seizures: A list of (start, end) tuples for each seizure in seconds
        from the beginning of the file.
    """
    seizures = []

    # Select annotation file and subject column
    # Convert the subject identifier from the EDF filename to the CSV column name
    annotationFile = Path(edfFile).parent / ANNOTATION_FILES[expert]
    subject = str(int(Path(edfFile).stem[3:]))

    # Load one-second binary seizure annotations
    # Restrict the annotations to the number of complete recording seconds
    labels = pd.read_csv(
        annotationFile,
        usecols=[subject],
        nrows=int(duration),
    )[subject]

    # Verify annotation length and values
    if len(labels) != int(duration):
        raise ValueError(f"Incorrect annotation length for {edfFile}.")

    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"Invalid seizure annotations for {edfFile}.")

    # Convert consecutive seizure seconds into start and end times
    # The onset is inclusive and the end time is exclusive
    seizureStart = None

    for second, label in enumerate(labels):
        if label == 1 and seizureStart is None:
            seizureStart = second
        elif label == 0 and seizureStart is not None:
            seizures.append((seizureStart, second))
            seizureStart = None

    # Handle a seizure continuing until the end of the recording
    if seizureStart is not None:
        seizures.append((seizureStart, len(labels)))

    return seizures


def loadAnnotationsFromEdf(edfFile: str, expert: str = "A") -> Annotations:
    """Loads annotations related to an EDF recording in the NICU dataset.

    Args:
        edfFile (str): full path to the EDF for which annotations should be extracted.
        expert (str): annotation expert (A, B, or C).

    Returns:
        Annotations: an Annotations object
    """
    expert = expert.upper()
    if expert not in ANNOTATION_FILES:
        raise ValueError("expert must be 'A', 'B', or 'C'")

    # dateTime and duration
    with pyedflib.EdfReader(edfFile) as edf:
        dateTime = edf.getStartdatetime()
        duration = edf.getFileDuration()

    # Get Seizure type
    seizureType = SeizureType.sz  # seizure types are not available for NICU

    # Load Seizures
    seizures = _loadSeizures(edfFile, expert, duration)

    # Confidence
    confidence = "n/a"  # confidence is not available for NICU

    # Channels
    channels = "n/a"  # channel-specific annotations are not available

    # Populate dictionary
    # Represent recordings without seizures by a background event
    # covering the entire recording duration
    if len(seizures) == 0:
        seizureType = EventType.bckg
        seizures.append((0, duration))

    # Convert seizure intervals into the standard epilepsy2bids annotation format
    annotations = Annotations()
    for seizure in seizures:
        annotations.events.append(
            Annotation(
                onset=seizure[0],
                duration=seizure[1] - seizure[0],
                eventType=seizureType,
                confidence=confidence,
                channels=channels,
                dateTime=dateTime,
                recordingDuration=duration,
            )
        )

    return annotations
