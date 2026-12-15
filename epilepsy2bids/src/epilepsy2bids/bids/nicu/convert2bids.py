from functools import partial
from importlib import resources as impresources
from pathlib import Path
import pandas as pd

# needed for the fix of some eeg files that have a non-standard header
import shutil
from contextlib import contextmanager
from tempfile import TemporaryDirectory

from ... import bids
from ...bids.convert2bids import BidsConverter
from ...load_annotations.nicu import ANNOTATION_FILES, loadAnnotationsFromEdf

# Locate the existing BIDS templates and NICU-specific dataset resources
BIDS_DIR = impresources.files(bids)
DATASET = BIDS_DIR / "nicu"


@contextmanager
def _compatibleEdf(edfFile: Path, expert: str):
    """Handle incorrect EDF+ declarations in NICU recordings."""
    edfFile = Path(edfFile)

    # Read EDF header and channel labels
    with open(edfFile, "rb") as f:
        header = f.read(256)

        if len(header) != 256:
            raise ValueError(f"Incomplete EDF header: {edfFile}")

        # The final four bytes of the fixed EDF header specify the channel count
        nChannels = int(header[252:256].decode("ascii").strip())
        labels = f.read(16 * nChannels)

        if len(labels) != 16 * nChannels:
            raise ValueError(f"Incomplete EDF channel labels: {edfFile}")

    # The reserved header field identifies the EDF+ recording format
    reserved = header[192:236]

    # Each channel label occupies a fixed-width field of 16 bytes
    channelLabels = [labels[i * 16 : (i + 1) * 16].strip() for i in range(nChannels)]

    # Detect EDF+C declaration without the mandatory annotations channel
    needsFix = (
        reserved == b"EDF+C" + b" " * 39 and b"EDF Annotations" not in channelLabels
    )

    # Normal recording: no changes
    if not needsFix:
        yield edfFile
        return

    # Correct the known inconsistency in a temporary copy
    # Preserve the original dataset files and remove the temporary copy
    # automatically after conversion
    with TemporaryDirectory(prefix="nicu_") as tempDir:
        correctedFile = Path(tempDir) / edfFile.name

        shutil.copyfile(edfFile, correctedFile)

        # Clear the incorrect EDF+ declaration without modifying signal data
        with open(correctedFile, "r+b") as f:
            f.seek(192)
            f.write(b" " * 44)

        # Make the expert annotations accessible to the existing loader
        # The annotation loader expects the CSV file beside the EDF recording
        annotationFile = edfFile.parent / ANNOTATION_FILES[expert]
        (Path(tempDir) / annotationFile.name).symlink_to(annotationFile.resolve())

        # print(f"Corrected EDF header: {edfFile.name}")

        yield correctedFile


def convert(root: Path, outDir: Path, expert: str = "A"):
    """Convert NICU EEG recordings and the selected expert annotations to EEG-BIDS."""
    root = Path(root)
    outDir = Path(outDir)

    # Select expert annotations
    expert = expert.upper()
    if expert not in ANNOTATION_FILES:
        raise ValueError("expert must be 'A', 'B', or 'C'")

    # Reuse the existing epilepsy2bids conversion pipeline, binding the
    # selected expert to the NICU-specific annotation loading function
    bidsConverter = BidsConverter(
        BIDS_DIR, DATASET, root, outDir, partial(loadAnnotationsFromEdf, expert=expert)
    )

    # Process recordings in numerical subject order
    for edfFile in sorted(root.glob("eeg*.edf"), key=lambda p: int(p.stem[3:])):
        print(edfFile)
        # Extract subject ID
        subject = f"{int(edfFile.stem[3:]):02d}"
        # Handle NICU-specific EDF header inconsistencies
        with _compatibleEdf(edfFile, expert) as readableEdf:
            # Record the selected annotation expert in the EEG metadata
            bidsConverter.buildBIDSHierarchy(
                [readableEdf], subject, addEegJsonDict={"expert": expert}
            )

    # Build participant metadata
    subjectInfo = pd.read_csv(root / "clinical_information.csv", dtype=str)
    subjectInfo = subjectInfo.set_index("EEG file")

    # Map the original clinical information columns to descriptive
    # column names for the BIDS participant metadata
    clinicalColumns = {
        "BW (g)": "birth_weight_g",
        "GA (weeks)": "gestational_age_weeks",
        "EEG to PMA (weeks)": "postmenstrual_age_weeks",
        "Diagnosis": "diagnosis",
        "Neuroimaging Findings": "neuroimaging_findings",
        "PNA of Imaging (days)": "imaging_postnatal_age_days",
        "Number of Reviewers Annotating Seizure": "seizure_reviewers",
        "Primary Localisation": "primary_localisation",
        "Other": "other",
    }

    participants = {"participant_id": [], "age": [], "sex": []}
    for column in clinicalColumns.values():
        participants[column] = []

    # Include participant metadata for subjects present in the output dataset
    for folder in sorted(outDir.glob("sub-*")):
        subject = folder.name
        # Recover the original NICU recording identifier from the BIDS subject ID
        originalSubjectName = f"eeg{int(subject[4:])}"

        if originalSubjectName not in subjectInfo.index:
            raise ValueError(f"Missing clinical metadata for {originalSubjectName}")

        row = subjectInfo.loc[originalSubjectName]

        participants["participant_id"].append(subject)
        # Retain neonatal age information in the separate clinical age fields
        participants["age"].append("n/a")

        sex = row["Gender"]
        participants["sex"].append(sex.lower() if pd.notna(sex) else "n/a")

        # Preserve the available clinical information and represent missing
        # values using the BIDS convention
        for originalColumn, bidsColumn in clinicalColumns.items():
            value = row[originalColumn]
            participants[bidsColumn].append(value if pd.notna(value) else "n/a")

    # Export participant and dataset metadata using the existing BIDS converter
    bidsConverter.saveMetadata(participants)
