import sys
from pathlib import Path

import mne
import numpy as np
import torch
import torch.nn as nn

from src.cbramod_szcore.preprocessing import preprocess_window

# Import the original authors' code without modifying it.
sys.path.insert(0, str(Path("CBraMod").resolve()))

from models.cbramod import CBraMod


EDF = "data/raw/siena/siena_sample.edf"
CHECKPOINT = "CBraMod/pretrained_weights/pretrained_weights.pth"


def main():
    # 1. Read real SzCORE-standardised EEG.
    raw = mne.io.read_raw_edf(EDF, preload=False, verbose=False)

    # 2. Convert into CBraMod's expected input format.
    x = preprocess_window(raw, start_seconds=0)
    raw.close()

    # Add the batch dimension.
    x = torch.from_numpy(x).unsqueeze(0)

    print("Input shape:", x.shape)

    # 3. Construct the original CBraMod backbone.
    model = CBraMod()

    # 4. Load the authors' pretrained weights.
    model.load_state_dict(
        torch.load(
            CHECKPOINT,
            map_location="cpu",
            weights_only=True,
        )
    )

    # 5. Extract learned features, rather than
    #    reconstructing EEG through the output projection.
    model.proj_out = nn.Identity()
    model.eval()

    # 6. Run inference on the CPU.
    with torch.inference_mode():
        features = model(x)

    print("Output shape:", features.shape)

    # 7. Validate the resulting features.
    assert features.shape == (1, 16, 10, 200)
    assert torch.isfinite(features).all()

    print("PASS: Pretrained CBraMod processes real SzCORE EEG.")


if __name__ == "__main__":
    main()
