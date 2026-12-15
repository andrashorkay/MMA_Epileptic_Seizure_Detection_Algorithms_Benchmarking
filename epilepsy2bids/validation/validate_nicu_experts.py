from pathlib import Path
import json

import numpy as np
import pandas as pd

from epilepsy2bids.annotations import Annotations
from epilepsy2bids.bids.nicu.convert2bids import convert
from epilepsy2bids.load_annotations.nicu import ANNOTATION_FILES


ROOT = Path("../data/raw/nicu")
OUTPUT = Path("../data/bids/nicu")
DURATION = 6993  # Duration of eeg1.edf in seconds
# Expected seizure duration in seconds and number of events for each expert
EXPECTED = {"B": (3141, 42), "C": (997, 36)}


for expert in ["B", "C"]:
    print(f"\nTesting expert {expert}")

    # Convert the dataset using the selected expert
    # Use separate output directories to preserve independent annotations
    outDir = Path(f"{OUTPUT}_{expert}")
    convert(root=ROOT, outDir=outDir, expert=expert)

    # Locate the exported events.tsv file
    eventsFile = (
        outDir
        / "sub-01"
        / "ses-01"
        / "eeg"
        / "sub-01_ses-01_task-szMonitoring_run-01_events.tsv"
    )

    assert eventsFile.exists()

    # Load the original 1-second seizure annotations
    # Restrict the annotation column to the recording duration
    originalMask = pd.read_csv(
        ROOT / ANNOTATION_FILES[expert], usecols=["1"], nrows=DURATION
    )["1"].to_numpy(dtype=int)

    # Load the exported BIDS annotations
    # Reconstruct the binary seizure mask at a resolution of one second
    annotations = Annotations.loadTsv(str(eventsFile))
    convertedMask = annotations.getMask(fs=1)

    # Verify that every seizure-labelled second is preserved
    # Exact equality also verifies the timing of individual seizure boundaries
    np.testing.assert_array_equal(originalMask, convertedMask)

    # Verify the expected seizure statistics
    expectedSeconds, expectedEvents = EXPECTED[expert]

    assert int(convertedMask.sum()) == expectedSeconds
    assert len(annotations.getEvents()) == expectedEvents

    print("Seizure seconds:", int(convertedMask.sum()))
    print("Number of events:", len(annotations.getEvents()))
    print(f"PASS: Expert {expert}")

print("\nPASS: All NICU expert annotations validated.")

# Verify that the exported EEG metadata identifies the correct annotation expert.
# This check assumes that the expert A dataset has already been converted.
for expert in ["A", "B", "C"]:
    jsonFile = (
        Path(f"../data/bids/nicu_{expert}")
        / "sub-01/ses-01/eeg"
        / "sub-01_ses-01_task-szMonitoring_run-01_eeg.json"
    )

    with open(jsonFile) as f:
        metadata = json.load(f)

    assert metadata["AnnotationExpert"] == expert
    print(expert, metadata["AnnotationExpert"])
