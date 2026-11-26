from pathlib import Path
import pandas as pd
import pyedflib

root = Path("data/raw/nicu")


from pathlib import Path

import pandas as pd
import pyedflib

root = Path("data/raw/nicu")

with pyedflib.EdfReader(str(root / "eeg1.edf")) as edf:
    print("Channels:", edf.getSignalLabels())
    print("Sampling frequencies:", edf.getSampleFrequencies())
    print("Duration:", edf.getFileDuration(), "seconds")
    print("Units:", [edf.getPhysicalDimension(i) for i in range(edf.signals_in_file)])

for filename in [
    "annotations_2017_A_fixed.csv",
    "annotations_2017_B.csv",
    "annotations_2017_C.csv",
]:
    labels = pd.read_csv(
        root / filename,
        usecols=["1"],
    )["1"].dropna()

    print(f"\n{filename}")
    print("Annotated seconds:", len(labels))
    print("Seizure seconds:", int((labels == 1).sum()))
