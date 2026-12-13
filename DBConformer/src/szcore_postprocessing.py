# Here, we compute the last steps to obtain seizure intervals from one recordin: we compute seizure intervals (in a SzCORE .tsv) by:
# 1. smoothing i.e moving average of each window with its neighbours (removes isolated peaks)
# 2. choosing a threshold st a window can be considered as a seizure if smoothed proba > threshold)
# 3. Merginng the consecutive seizure windows in one interval [t_a, t_b + 4]
# 4. filling short gaps between intervals, drop too short intervals
# 5. Writing the tsv file (one line per interval in the SzCORE .tsv format) 
#
#
# To run (the main) from DBConformer/ :
#     python3 -m src.szcore_postprocessing path/to/file_eeg.edf path/to/output_events.tsv

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from src.nicu_preprocessing import DUREE_FENETRE

COLONNES = ["onset", "duration", "eventType", "confidence", "channels", "dateTime", "recordingDuration"]


@dataclass
class Reglages:
    largeur: int = 3        # number of windows in the moving average (3 = the window + its 2 neighbours)
    seuil: float = 0.5      # we picked the same decision rule as in training (proba > 0.5)
    trou_max: float = 0.0   # fill gaps <= trou_max secs between two intervals (0 = off)
    duree_min: float = 10.0  # drop intervals shorter than duree_min secs (0 means it's off)


def lisser(p: np.ndarray, largeur: int = 3) -> np.ndarray:  # ! At the edges, we average only the neighbours that exist!
    if largeur <= 1 or len(p) == 0:
        return p.astype(float)
    noyau = np.ones(largeur)
    milieu = slice(largeur // 2, largeur // 2 + len(p))
    somme = np.convolve(p, noyau)[milieu]
    nombre = np.convolve(np.ones(len(p)), noyau)[milieu]
    return somme / nombre


def seuiller(p: np.ndarray, seuil: float = 0.5) -> np.ndarray:
    return p > seuil


def fusionner(decision: np.ndarray, debuts: np.ndarray, duree: float = DUREE_FENETRE) -> list:
    intervalles = []
    k = 0
    while k < len(decision):
        if decision[k]:
            a = k
            while k + 1 < len(decision) and decision[k + 1]:
                k += 1
            intervalles.append((float(debuts[a]), float(debuts[k] + duree)))
        k += 1
    return intervalles


def nettoyer(intervalles: list, trou_max: float = 0.0, duree_min: float = 0.0) -> list:
    # we fill short gaps and drop short intervals 
    colles = []
    for debut, fin in intervalles:
        if colles and debut - colles[-1][1] <= trou_max:
            colles[-1] = (colles[-1][0], fin)
        else:
            colles.append((debut, fin))
    return [(d, f) for d, f in colles if f - d >= duree_min]


def probas_vers_intervalles(debuts, probas, reglages: Reglages = Reglages()) -> list:
    decision = seuiller(lisser(np.asarray(probas), reglages.largeur), reglages.seuil)
    return nettoyer(fusionner(decision, np.asarray(debuts)), reglages.trou_max, reglages.duree_min)


def ecrire_tsv(intervalles: list, sortie, duree_enregistrement: float, date_debut: datetime | None = None):
    # recordingDuration must be the full length of the recording, otherwise SzCORE cannot score the file! 
    date = date_debut.strftime("%Y-%m-%d %H:%M:%S") if date_debut is not None else "n/a"
    lignes = ["\t".join(COLONNES)]
    if intervalles:
        for debut, fin in intervalles:
            lignes.append("\t".join([f"{debut:.2f}", f"{fin - debut:.2f}", "sz", "n/a", "n/a",
                                     date, f"{duree_enregistrement:.2f}"]))
    else:  
        lignes.append("\t".join(["0.00", f"{duree_enregistrement:.2f}", "bckg", "n/a", "n/a",
                                 date, f"{duree_enregistrement:.2f}"]))
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text("\n".join(lignes) + "\n")

# We check the result on one of the Siena recording. Here, we check the full chain from data reading to the writing of the tsv file
# returns a .tsv : DBConformer/results/szcore_siena/sub-00/ses-01/eeg/
if __name__ == "__main__":
    import sys

    import mne

    from src.entrainement_final import charger_modele
    from src.szcore_prediction import predire_fichier

    fichier, sortie = Path(sys.argv[1]), Path(sys.argv[2])
    modele, _ = charger_modele()
    res = predire_fichier(modele, fichier)                      # steps 1 + 2
    intervalles = probas_vers_intervalles(res["debuts"], res["probas"])  # steps 3a-3d
    date = mne.io.read_raw_edf(fichier, preload=False, verbose="error").info["meas_date"]
    ecrire_tsv(intervalles, sortie, res["secondes_signal"], date)  # step 3e

    print(f"{len(intervalles)} crise(s) détectée(s) dans {fichier.name} :")
    for d, f in intervalles:
        print(f"  {d:7.0f} s -> {f:7.0f} s  ({f - d:.0f} s)")
    print(f"écrit : {sortie}")
