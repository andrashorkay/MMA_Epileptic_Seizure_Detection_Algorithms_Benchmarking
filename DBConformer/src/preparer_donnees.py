# Preprocessing of all the NICU babies that have anotated crises from the 3 experts (40 babies).
# 
# Lancer depuis DBConformer/ :
    #3python3 -m src.preparer_donnees             all the available babies
    # python3 -m src.preparer_donnees 1 4 5      only some selected babies

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.nicu_preprocessing import NICU_DIR, RACINE, pretraiter_bebe

DOSSIER_PRETRAITE = RACINE / "data/processed/nicu"


def bebes_consensus(dossier: Path = NICU_DIR) -> list[int]:
    info = pd.read_csv(dossier / "clinical_information.csv")
    colonne = "Number of Reviewers Annotating Seizure"
    return sorted(info.loc[info[colonne] == 3, "ID"].astype(int).tolist())


def preparer(bebes, source: Path = NICU_DIR, cible: Path = DOSSIER_PRETRAITE):
    cible.mkdir(parents=True, exist_ok=True)
    faits = []
    for bebe in bebes:
        if not (source / f"eeg{bebe}.edf").exists():
            print(f"bébé {bebe:2d} : fichier absent, sauté")
            continue
        r = pretraiter_bebe(bebe, source)
        np.savez(cible / f"bebe_{bebe}.npz", X=r["X"], y=r["y"], plates=r["plates"])
        print(f"bébé {bebe:2d} : {len(r['y']):5d} fenêtres, {r['y'].sum():4d} en crise, "
              f"{r['plates'].sum():4d} plates")
        faits.append(bebe)
    return faits


if __name__ == "__main__":
    demandes = [int(a) for a in sys.argv[1:]] or bebes_consensus()
    faits = preparer(demandes)
    print(f"\n{len(faits)} bébé(s) enregistrés dans {DOSSIER_PRETRAITE}")
