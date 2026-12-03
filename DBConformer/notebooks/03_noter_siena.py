# Check of the full SzCORE chain and official scoring tool on out only downloaded Siena recording
# For the scoring tool to apply, we  put the recording in a mini BIDS dataset (same folder tree as the real one: sub-00/ses-01/eeg/)
# Then, we run our scriptto get the tsv file (results/szcore_siena_mini/hyp/.../_events.tsv)
# Eventually, we run the official scoring tool (results/szcore_siena_mini/score.json)
# This checks that the official tool accepts our .tsv (format and folder tree).
# to run from DBConformer/ : python3 notebooks/03_noter_siena.py

import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src.entrainement_final import charger_modele  
from src.szcore_dataset import traiter_dataset  
from szcore_evaluation.evaluate import evaluate_dataset  

NOM = "sub-00_ses-01_task-szMonitoring_run-03"
SOURCE = RACINE / "data/raw/szcore_siena"
SORTIE = RACINE / "results/szcore_siena_mini"

with tempfile.TemporaryDirectory() as tmp:
    # We creat a  mini BIDS dataset containing our recording and the doctors' answer, in the official folder tree
    dossier = Path(tmp) / "sub-00" / "ses-01" / "eeg"
    dossier.mkdir(parents=True)
    shutil.copy(SOURCE / f"{NOM}_eeg.edf", dossier)
    shutil.copy(SOURCE / f"{NOM}_events.tsv", dossier)

    # we run the model on the dataset
    modele, _ = charger_modele()
    traiter_dataset(modele, tmp, SORTIE / "hyp", refaire=True)

    # we score
    evaluate_dataset(Path(tmp), SORTIE / "hyp", SORTIE / "score.json")

# Show both answers and the score
def lire(tsv):
    t = pd.read_csv(tsv, sep="\t")
    return [(o, o + d) for o, d, e in zip(t["onset"], t["duration"], t["eventType"]) if str(e).startswith("sz")]

print("\nCrises des médecins :", lire(SOURCE / f"{NOM}_events.tsv"))
print("Nos crises          :", lire(SORTIE / "hyp/sub-00/ses-01/eeg" / f"{NOM}_events.tsv"))

score = json.loads((SORTIE / "score.json").read_text())
print("\nNote officielle SzCORE :")
print(f"  {'':13s} {'sensibilité':>11s} {'précision':>10s} {'F1':>6s} {'FA/jour':>8s}")
for nom, cle in [("par échantillon", "sample_results"), ("par événement", "event_results")]:
    r = score[cle]
    print(f"  {nom:13s} {r['sensitivity']:11.2f} {r['precision']:10.2f} {r['f1']:6.2f} {r['fpRate']:8.1f}")
print(f"\nNote enregistrée : {SORTIE / 'score.json'}")
