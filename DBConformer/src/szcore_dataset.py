# Runs the full model on EVERY recording of a BIDS dataset (Siena, CHB-MIT).
# For each _eeg.edf file, we write its corresponding _events.tsv
# i.e we build the same folder tree as the dataset, which is what the scoring tool expects
#
# Run from DBConformer/ :
#     python3 -m src.szcore_dataset path/to/BIDS_Siena results/szcore_siena
# Then score with the official tool :
#     python3 -m szcore_evaluation path/to/BIDS_Siena results/szcore_siena results/score_siena.json

import argparse
import time
from pathlib import Path

import mne

from src.entrainement_final import FICHIER_POIDS, charger_modele
from src.szcore_postprocessing import Reglages, ecrire_tsv, probas_vers_intervalles
from src.szcore_prediction import predire_fichier


def chemin_sortie(edf: Path, entree: Path, sortie: Path) -> Path:
    # <entree>/sub-00/.../x_eeg.edf  ->  <sortie>/sub-00/.../x_events.tsv
    relatif = edf.relative_to(entree)
    return sortie / relatif.parent / relatif.name.replace("_eeg.edf", "_events.tsv")


def detecter_fichier(modele, edf: Path, tsv: Path, reglages: Reglages = Reglages(), appareil="cpu") -> list:
    # One recording: .edf -> seizure intervals -> .tsv
    res = predire_fichier(modele, edf, appareil)                       # steps 1 + 2
    intervalles = probas_vers_intervalles(res["debuts"], res["probas"], reglages)  # step 3
    date = mne.io.read_raw_edf(edf, preload=False, verbose="error").info["meas_date"]
    ecrire_tsv(intervalles, tsv, res["secondes_signal"], date)
    return intervalles


def traiter_dataset(modele, entree, sortie, reglages: Reglages = Reglages(), appareil="cpu",
                    refaire=False) -> dict:
    entree, sortie = Path(entree), Path(sortie)
    fichiers = sorted(entree.rglob("*_eeg.edf"))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier *_eeg.edf dans {entree}")

    faits, sautes, erreurs = [], [], {}
    for i, edf in enumerate(fichiers, 1):
        tsv = chemin_sortie(edf, entree, sortie)
        if tsv.exists() and not refaire:
            sautes.append(edf)
            continue
        debut = time.time()
        try:
            intervalles = detecter_fichier(modele, edf, tsv, reglages, appareil)
        except Exception as e:  # one bad recording must not stop the whole dataset
            erreurs[str(edf)] = repr(e)
            print(f"[{i}/{len(fichiers)}] ERREUR {edf.name} : {e!r}", flush=True)
            continue
        faits.append(edf)
        print(f"[{i}/{len(fichiers)}] {edf.name} : {len(intervalles)} crise(s) "
              f"({time.time() - debut:.0f} s)", flush=True)

    print(f"Fini : {len(faits)} traités, {len(sautes)} déjà faits, {len(erreurs)} erreurs")
    return {"faits": faits, "sautes": sautes, "erreurs": erreurs}


def lire_arguments(liste=None):
    p = argparse.ArgumentParser(description="SzCORE : .edf -> .tsv pour tout un dataset BIDS")
    p.add_argument("entree", help="dossier du dataset BIDS (contient sub-XX/...)")
    p.add_argument("sortie", help="dossier où écrire les .tsv (même arborescence)")
    p.add_argument("--poids", default=str(FICHIER_POIDS))
    p.add_argument("--appareil", default="auto", help="auto, cpu ou cuda")
    p.add_argument("--refaire", action="store_true", help="réécrire les .tsv qui existent déjà")
    return p.parse_args(liste)


if __name__ == "__main__":
    import torch

    args = lire_arguments()
    appareil = args.appareil if args.appareil != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    modele, _ = charger_modele(args.poids, appareil)
    r = traiter_dataset(modele, args.entree, args.sortie, Reglages(), appareil, args.refaire)
    if r["erreurs"]:
        print("Fichiers en erreur :")
        for f, e in r["erreurs"].items():
            print(f"  {f} : {e}")
