from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyedflib

from epilepsy2bids.annotations import Annotations
from epilepsy2bids.bids.nicu.convert2bids import convert
from epilepsy2bids.load_annotations.nicu import ANNOTATION_FILES


ROOT = Path("../data/raw/nicu")
BIDS_ROOT = Path("../data/bids")
REFERENCE = BIDS_ROOT / "nicu_A_full"

# Use the previously converted expert A dataset as the EEG and metadata reference
EXPERTS = ["B", "C"]
N_SUBJECTS = 79
FS = 256
# Compare EEG samples in five-minute chunks to limit memory consumption
CHUNK_SIZE = 300 * FS

results = []


def getFiles(outDir, subject):
    """Get paths to the EEG, events, and JSON files."""
    base = (
        outDir
        / f"sub-{subject}"
        / "ses-01"
        / "eeg"
        / f"sub-{subject}_ses-01_task-szMonitoring_run-01"
    )

    return (
        Path(str(base) + "_eeg.edf"),
        Path(str(base) + "_events.tsv"),
        Path(str(base) + "_eeg.json"),
    )


# Load expert A participant metadata for comparison
# Preserve missing-value identifiers and the original metadata representation
referenceParticipants = pd.read_csv(
    REFERENCE / "participants.tsv", sep="\t", dtype=str, keep_default_na=False
)

assert len(referenceParticipants) == N_SUBJECTS


for expert in EXPERTS:
    print(f"\n{'=' * 50}")
    print(f"Converting NICU dataset - Expert {expert}")
    print(f"{'=' * 50}")

    # Preserve each expert's annotations in a separate BIDS dataset
    outDir = BIDS_ROOT / f"nicu_{expert}_full"

    # 1. Convert all 79 recordings
    convert(root=ROOT, outDir=outDir, expert=expert)

    print(f"\nPASS: Expert {expert} conversion completed.")

    # 2. Validate participant metadata
    participants = pd.read_csv(
        outDir / "participants.tsv", sep="\t", dtype=str, keep_default_na=False
    )

    # Verify that all subjects are represented exactly once
    assert len(participants) == N_SUBJECTS
    assert participants["participant_id"].nunique() == N_SUBJECTS

    # Participant metadata should remain identical across annotation experts,
    # irrespective of the order in which the subjects are listed
    pd.testing.assert_frame_equal(
        referenceParticipants.sort_values("participant_id").reset_index(drop=True),
        participants.sort_values("participant_id").reset_index(drop=True),
    )

    print("PASS: Participant metadata")

    # 3. Load original expert annotations
    labelTable = pd.read_csv(ROOT / ANNOTATION_FILES[expert])

    totalSeizures = 0
    totalSeizureSeconds = 0

    # 4. Validate every converted recording
    for i in range(1, N_SUBJECTS + 1):
        subject = f"{i:02d}"

        referenceEdf, _, _ = getFiles(REFERENCE, subject)

        convertedEdf, eventsFile, jsonFile = getFiles(outDir, subject)

        # Verify that all required recording files exist
        assert referenceEdf.exists()
        assert convertedEdf.exists()
        assert eventsFile.exists()
        assert jsonFile.exists()

        # Verify expert identifier
        with open(jsonFile) as f:
            metadata = json.load(f)

        assert metadata["AnnotationExpert"] == expert

        # 5. Validate EEG against expert A export
        # Changing the annotation expert must not alter the EEG signals
        with (
            pyedflib.EdfReader(str(referenceEdf)) as ref,
            pyedflib.EdfReader(str(convertedEdf)) as edf,
        ):
            # Verify the expected number and ordering of standardised channels
            assert ref.signals_in_file == 19
            assert edf.signals_in_file == 19

            assert ref.getSignalLabels() == edf.getSignalLabels()

            referenceFs = ref.getSampleFrequencies()
            convertedFs = edf.getSampleFrequencies()

            # Verify identical sampling frequencies across all channels
            np.testing.assert_array_equal(referenceFs, convertedFs)

            assert np.all(convertedFs == FS)

            referenceSamples = ref.getNSamples()
            convertedSamples = edf.getNSamples()

            # Verify that no samples have been added or removed
            np.testing.assert_array_equal(referenceSamples, convertedSamples)

            duration = ref.getFileDuration()

            # Ensure that the recording duration is unchanged and corresponds
            # to a whole number of seconds for annotation comparison
            assert duration == edf.getFileDuration()
            assert abs(duration - round(duration)) < 1e-6

            duration = int(round(duration))

            for channel in range(19):
                # Ensure identical EDF scaling and units
                refHeader = ref.getSignalHeader(channel)
                outHeader = edf.getSignalHeader(channel)

                for key in [
                    "dimension",
                    "physical_min",
                    "physical_max",
                    "digital_min",
                    "digital_max",
                ]:
                    assert refHeader[key] == outHeader[key], (
                        f"EDF header mismatch: eeg{i}, channel {channel}, {key}"
                    )

                nSamples = int(referenceSamples[channel])

                # Compare every digital sample in chunks
                # Use digital rather than physical values to avoid introducing
                # floating-point differences during signal conversion
                for start in range(0, nSamples, CHUNK_SIZE):
                    n = min(CHUNK_SIZE, nSamples - start)
                    referenceData = ref.readSignal(
                        channel, start=start, n=n, digital=True
                    )
                    convertedData = edf.readSignal(
                        channel, start=start, n=n, digital=True
                    )

                    # Require exact sample equality rather than approximate
                    # numerical agreement between the exported signals
                    np.testing.assert_array_equal(
                        referenceData,
                        convertedData,
                        err_msg=(
                            f"EEG mismatch: eeg{i}, expert {expert}, channel {channel}"
                        ),
                    )

        # 6. Validate seizure annotations
        # Extract the original annotations over the recording duration,
        # excluding any padding beyond the end of the recording
        labels = labelTable[str(i)].iloc[:duration]

        assert len(labels) == duration
        assert not labels.isna().any()
        assert labels.isin([0, 1]).all()

        originalMask = labels.to_numpy(dtype=np.int8)
        annotations = Annotations.loadTsv(str(eventsFile))

        # Reconstruct the exported seizure mask at the original one-second resolution
        convertedMask = annotations.getMask(fs=1)

        # Verify exact preservation of seizure timing and duration
        np.testing.assert_array_equal(
            originalMask,
            convertedMask,
            err_msg=(f"Annotation mismatch: eeg{i}, expert {expert}"),
        )

        # Count seizure events independently
        # Padding with zeros ensures that seizures beginning at the first
        # second or continuing until the recording ends are handled correctly
        expectedEvents = int(np.sum(np.diff(np.r_[0, originalMask, 0]) == 1))

        nSeizures = len(annotations.getEvents())
        nSeizureSeconds = int(convertedMask.sum())

        assert nSeizures == expectedEvents

        # Accumulate dataset-level seizure statistics for the selected expert
        totalSeizures += nSeizures
        totalSeizureSeconds += nSeizureSeconds

        # Record the validation outcome and seizure statistics for each subject
        results.append(
            {
                "subject": f"sub-{subject}",
                "expert": expert,
                "duration_s": duration,
                "seizures": nSeizures,
                "seizure_seconds": nSeizureSeconds,
                "eeg_validated": True,
                "annotations_validated": True,
            }
        )

        print(
            f"PASS: eeg{i}.edf | "
            f"Expert: {expert} | "
            f"Seizures: {nSeizures} | "
            f"Seizure seconds: {nSeizureSeconds}"
        )

    print(f"\nPASS: All 79 recordings - Expert {expert}")
    print("Total seizures:", totalSeizures)
    print("Total seizure seconds:", totalSeizureSeconds)


# 7. Save validation summary
# Produce a subject-level validation record for both annotation experts
summary = pd.DataFrame(results)

summaryFile = BIDS_ROOT / "nicu_BC_validation_summary.csv"
summary.to_csv(summaryFile, index=False)

print(f"\nValidation summary saved to {summaryFile}")
print("\nPASS: Experts B and C fully validated.")
