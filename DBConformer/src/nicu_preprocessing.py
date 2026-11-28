""" Data loader : prétraitement d'un bébé du dataset NICU.

Entrée  : numéro du bébé (1 à 79).
Sortie  : X de taille (N, 18, 1024)  -> N fenêtres de 4 s, 18 voies bipolaires
          y de taille (N,)           -> 1 = crise, 0 = pas de crise
Etapes:
    1. 19 électrodes -> 18 voies bipolaires
    2. découpe en fenêtres de 4 s (sans chevauchement)
    3. filtre 50 Hz + passe-bande 0,5-50 Hz (fenêtre par fenêtre)
    4. label = vote majoritaire des 3 experts

Pour run depuis le dossier DBConformer/ :
    python3 -m src.nicu_preprocessing 1
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt

RACINE = Path(__file__).resolve().parents[1]
NICU_DIR = RACINE / "data/raw/nicu"

FS = 256                  # échantillons par seconde
DUREE_FENETRE = 4         # secondes
LONGUEUR = FS * DUREE_FENETRE  # 1024 échantillons


# On assume le banana montage
PAIRES_BIPOLAIRES = [
    ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),   
    ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),   
    ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),   
    ("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),   
    ("Fz", "Cz"), ("Cz", "Pz"),                                
]

FICHIERS_EXPERTS = (
    "annotations_2017_A_fixed.csv",
    "annotations_2017_B.csv",
    "annotations_2017_C.csv",
)



# Lecture du fichier

def lire_eeg(bebe: int, dossier: Path = NICU_DIR) -> tuple[np.ndarray, list[str]]:
    # Lit eeg{bebe}.edf et renvoie U (19, T) en microvolts et les 19 noms d'électrodes
    raw = mne.io.read_raw_edf(dossier / f"eeg{bebe}.edf", preload=True, verbose="error")
    if raw.info["sfreq"] != FS:
        raise ValueError(f"Fréquence inattendue : {raw.info['sfreq']} Hz au lieu de {FS}")
    # On garde les 19 voies EEG (on jette l'ECG et la respiration).
    voies_eeg = [c for c in raw.ch_names if c.startswith("EEG ")]
    raw.pick(voies_eeg)
    noms = [nom_electrode(c) for c in voies_eeg]
    U = raw.get_data() * 1e6  # MNE renvoie des volts -> on repasse en µV
    return U, noms


def nom_electrode(voie: str) -> str:
    # "EEG Fp1-REF" -> "Fp1". Certains fichiers écrivent "-Ref" (on a eu le problème au bébé 4) il faut qu'on accepte les deux
    nom = voie.removeprefix("EEG ")
    if nom.upper().endswith("-REF"):
        nom = nom[:-4]
    return nom


def lire_vote_par_seconde(bebe: int, dossier: Path = NICU_DIR) -> np.ndarray:
    # Vote majoritaire des 3 experts, seconde par seconde (1 = crise)
    experts = []
    for f in FICHIERS_EXPERTS:
        colonne = pd.read_csv(dossier / f)[str(bebe)].dropna().to_numpy()
        experts.append(colonne)
    n = min(len(e) for e in experts)
    somme = sum(e[:n] for e in experts)
    return (somme >= 2).astype(int)  # au moins 2 experts sur 3



# Transformations (en bipolaire et découpage)
def montage_bipolaire(U: np.ndarray, noms: list[str]) -> np.ndarray:
    # B = M U : chaque ligne de B est la différence de deux électrodes voisines
    B = np.empty((len(PAIRES_BIPOLAIRES), U.shape[1]))
    for k, (a, b) in enumerate(PAIRES_BIPOLAIRES):
        B[k] = U[noms.index(a)] - U[noms.index(b)]
    return B


def decouper(B: np.ndarray, n_fenetres: int) -> np.ndarray:
    # (18, T) -> (n_fenetres, 18, 1024), fenêtres consécutives sans chevauchement
    B = B[:, : n_fenetres * LONGUEUR]
    # reshape : on coupe l'axe du temps en (n_fenetres, 1024)
    return B.reshape(B.shape[0], n_fenetres, LONGUEUR).transpose(1, 0, 2) 


def filtrer(X: np.ndarray) -> np.ndarray:
    # On applique le filtre 50 Hz puis le passe-bande 0,5-50 Hz sur chaque fenêtre (dernier axe).
    # Type de filtre non précisé par les auteurs (ici = Butterworth ordre 4),

    b_notch, a_notch = iirnotch(w0=50, Q=30, fs=FS)
    X = filtfilt(b_notch, a_notch, X, axis=-1)
    sos = butter(4, [0.5, 50], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def etiqueter(vote: np.ndarray, n_fenetres: int) -> np.ndarray:
    # Une fenêtre (4 s) = crise si au moins 2 de ses 4 secondes sont en crise (notre choix)
    par_fenetre = vote[: n_fenetres * DUREE_FENETRE].reshape(n_fenetres, DUREE_FENETRE)
    return (par_fenetre.sum(axis=1) >= 2).astype(int)


def fenetres_plates(X: np.ndarray, seuil_uv: float = 1.0) -> np.ndarray:
    # True pour les fenêtres sans signal (écart-type moyen < 1 µV)
    # On ne les supprime pas ici : la décision (garder / jeter) reste à prendre.

    return X.std(axis=-1).mean(axis=-1) < seuil_uv

# Enchainement

def pretraiter_bebe(bebe: int, dossier: Path = NICU_DIR) -> dict:
    # Prétraitement complet d'un bébé. Renvoie un dictionnaire avec X, y et des infos
    U, noms = lire_eeg(bebe, dossier)
    vote = lire_vote_par_seconde(bebe, dossier)


    secondes = min(U.shape[1] // FS, len(vote))
    n_fenetres = secondes // DUREE_FENETRE

    B = montage_bipolaire(U, noms)
    X = filtrer(decouper(B, n_fenetres)).astype(np.float32)
    y = etiqueter(vote, n_fenetres)

    return {
        "X": X,
        "y": y,
        "plates": fenetres_plates(X),
        "bebe": bebe,
        "secondes_signal": U.shape[1] / FS,
        "secondes_annotees": len(vote),
    }


if __name__ == "__main__":
    import sys

    bebe = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    r = pretraiter_bebe(bebe)
    X, y = r["X"], r["y"]
    print(f"Bébé {bebe}")
    print(f"  durée signal      : {r['secondes_signal']:.0f} s")
    print(f"  durée annotée     : {r['secondes_annotees']} s")
    print(f"  X                 : {X.shape}  (fenêtres, voies, échantillons)")
    print(f"  y                 : {y.shape}")
    print(f"  fenêtres crise    : {y.sum()}  ({100 * y.mean():.1f} %)")
    print(f"  fenêtres plates   : {r['plates'].sum()}")
