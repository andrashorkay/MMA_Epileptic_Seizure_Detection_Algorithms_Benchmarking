# Data loader: pretraitement of a baby from the NICU dataset. 
# Take the baby number and returns: 
#   X of shape (N, 18, 1024)  -> N windows of 4 s, 18 bipolar channels
#   y of shape (N,)           -> 1 = seizure, 0 = no seizure
# run from  DBConformer/ :
   # python3 -m src.nicu_preprocessing 1

from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt

RACINE = Path(__file__).resolve().parents[1]
NICU_DIR = RACINE / "data/raw/nicu"

FS = 256                  
DUREE_FENETRE = 4        
LONGUEUR = FS * DUREE_FENETRE  


# We assume the banana montage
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



# File reading 

def lire_eeg(bebe: int, dossier: Path = NICU_DIR) -> tuple[np.ndarray, list[str]]:
   
    raw = mne.io.read_raw_edf(dossier / f"eeg{bebe}.edf", preload=True, verbose="error")
    if raw.info["sfreq"] != FS:
        raise ValueError(f"Fréquence inattendue : {raw.info['sfreq']} Hz au lieu de {FS}")
    
    voies_eeg = [c for c in raw.ch_names if c.startswith("EEG ")]
    raw.pick(voies_eeg)
    noms = [nom_electrode(c) for c in voies_eeg]
    U = raw.get_data() * 1e6  # we switch from V to micro-V
    return U, noms


def nom_electrode(voie: str) -> str:
    nom = voie.removeprefix("EEG ")
    if nom.upper().endswith("-REF"):
        nom = nom[:-4]
    return nom


def lire_vote_par_seconde(bebe: int, dossier: Path = NICU_DIR) -> np.ndarray:
    # Majoritary vote of the three expert (sec by sec)
    experts = []
    for f in FICHIERS_EXPERTS:
        colonne = pd.read_csv(dossier / f)[str(bebe)].dropna().to_numpy()
        experts.append(colonne)
    n = min(len(e) for e in experts)
    somme = sum(e[:n] for e in experts)
    return (somme >= 2).astype(int)  



# Bipolar transformation
def montage_bipolaire(U: np.ndarray, noms: list[str]) -> np.ndarray:
    B = np.empty((len(PAIRES_BIPOLAIRES), U.shape[1]))
    for k, (a, b) in enumerate(PAIRES_BIPOLAIRES):
        B[k] = U[noms.index(a)] - U[noms.index(b)]
    return B


def decouper(B: np.ndarray, n_fenetres: int) -> np.ndarray:
    B = B[:, : n_fenetres * LONGUEUR]
    return B.reshape(B.shape[0], n_fenetres, LONGUEUR).transpose(1, 0, 2) 


def filtrer(X: np.ndarray) -> np.ndarray:

    b_notch, a_notch = iirnotch(w0=50, Q=30, fs=FS)
    X = filtfilt(b_notch, a_notch, X, axis=-1)
    sos = butter(4, [0.5, 50], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def etiqueter(vote: np.ndarray, n_fenetres: int) -> np.ndarray:
    par_fenetre = vote[: n_fenetres * DUREE_FENETRE].reshape(n_fenetres, DUREE_FENETRE)
    return (par_fenetre.sum(axis=1) >= 2).astype(int)


def fenetres_plates(X: np.ndarray, seuil_uv: float = 1.0) -> np.ndarray:
    # We don't throw the flat windows away.  
    return X.std(axis=-1).mean(axis=-1) < seuil_uv

# Altogether

def pretraiter_bebe(bebe: int, dossier: Path = NICU_DIR) -> dict:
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
