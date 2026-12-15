"""Download the PySeizure model weights from the GitHub release.
    Run from the PySeizure folder: python scripts/download_weights.py
"""

import sys
import urllib.request
from pathlib import Path

OWNER = "andrashorkay" 
REPO = "MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking"
TAG = "pyseizure-weights-v1"
FILENAME = "models_weights_PySeizure.zip"

URL = f"https://github.com/{OWNER}/{REPO}/releases/download/{TAG}/{FILENAME}"
DEST = Path(__file__).resolve().parent.parent / "weights" / FILENAME


def progress(blocks, block_size, total):
    if total > 0:
        pct = min(100, blocks * block_size * 100 // total)
        print(f"\rDownloading {FILENAME}: {pct}%", end="", flush=True)


def main():
    if DEST.exists():
        print(f"Already present: {DEST}")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(DEST.suffix + ".part")
    try:
        urllib.request.urlretrieve(URL, tmp, progress)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        sys.exit(f"\nDownload failed: {e}\nURL: {URL}")
    tmp.rename(DEST)
    print(f"\nSaved to {DEST}")


if __name__ == "__main__":
    main()