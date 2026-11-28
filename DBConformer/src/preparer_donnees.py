"""Preprocessing de tous les bébés (1 fois)
Pour chaque bébé : data/raw/nicu/eegN.edf  ->  data/processed/nicu/bebe_N.npz
(contient X (N, 18, 1024), y (N,) et plates (N,)).

Par défaut on prend les bébés dont les crises ont été
annotées par les 3 experts (cf le fichier clinical_information.csv).
Les bébés dont le fichier EDF n'est pas présent sont simplement sautés. 

Lancer depuis DBConformer/ :
    python3 -m src.preparer_donnees            # tous les bébés du consensus présents
    python3 -m src.preparer_donnees 1 4 5      # seulement ces bébésinto a single number ranging from 0 to 1.
    
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.nicu_preprocessing import NICU_DIR, RACINE, pretraiter_bebe

DOSSIER_PRETRAITE = RACINE / "data/processed/nicu"


def bebes_consensus(dossier: Path = NICU_DIR) -> list[int]:
    # Les bébés dont les crises ont été vues par les 3 experts (40 bébés)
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
