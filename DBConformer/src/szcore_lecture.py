# Here, the goal is to read a SzCore recording and preprocess it (cut into 4s windows) for the DBConformer model to be applicable
# Very similar to the NICU preprocessing. But now, we take an edf file and return X (N windows x 18 channels x 1024) with the recordings converted int MicroVolts!
# Here there's no label (they're kept for th performance comparison)

from pathlib import Path

import mne
import numpy as np

from src.nicu_preprocessing import (
    DUREE_FENETRE,
    FS,
    LONGUEUR,
    PAIRES_BIPOLAIRES,
    decouper,
    fenetres_plates,
    filtrer,
    montage_bipolaire,
)


ELECTRODES = sorted({e for paire in PAIRES_BIPOLAIRES for e in paire} | {"Fz", "Cz", "Pz"})

# CHB-MIT uses the new electrode names
SYNONYMES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def nom_electrode(voie: str) -> str | None:
    # We make sure to accept the notations differences ("FP1-AVG", "EEG Fp1-Avg").
    nom = voie.strip().removeprefix("EEG ").strip()
    if nom.upper().endswith("-AVG"):
        nom = nom[:-4]
    nom = SYNONYMES.get(nom.upper(), nom)
    for e in ELECTRODES:
        if nom.upper() == e.upper():
            return e
    return None


def lire_signal(raw: mne.io.BaseRaw) -> tuple[np.ndarray, list[str]]:
    if raw.info["sfreq"] != FS:
        raise ValueError(f"Fréquence inattendue : {raw.info['sfreq']} Hz au lieu de {FS}")

    voies, noms = [], []
    for voie in raw.ch_names:
        nom = nom_electrode(voie)
        if nom is not None:
            if nom in noms:
                raise ValueError(f"Électrode {nom} présente deux fois")
            voies.append(voie)
            noms.append(nom)

    manquantes = sorted(set(ELECTRODES) - set(noms))
    if manquantes:
        raise ValueError(f"Électrodes manquantes : {manquantes}")

    U = raw.get_data(picks=voies) * 1e6
    return U, noms


def lire_bipolaire(raw: mne.io.BaseRaw) -> np.ndarray | None:
    # For recordings already stored as 18 bipolar channels (CHB-MIT)
    trouvees = {}
    for voie in raw.ch_names:
        parties = voie.strip().removeprefix("EEG ").split("-")
        if len(parties) == 2:
            a, b = nom_electrode(parties[0]), nom_electrode(parties[1])
            if a is not None and b is not None:
                trouvees[(a, b)] = voie
    voies, signes = [], []
    for a, b in PAIRES_BIPOLAIRES:
        if (a, b) in trouvees:
            voies.append(trouvees[(a, b)])
            signes.append(1.0)
        elif (b, a) in trouvees:
            voies.append(trouvees[(b, a)])
            signes.append(-1.0)
        else:
            return None
    return raw.get_data(picks=voies) * 1e6 * np.array(signes)[:, None]


def pretraiter_raw(raw: mne.io.BaseRaw) -> dict:
    # preprocessing of a complete recording (opened with mne)
    if raw.info["sfreq"] != FS:
        raise ValueError(f"Fréquence inattendue : {raw.info['sfreq']} Hz au lieu de {FS}")
    try:
        U, noms = lire_signal(raw)
        B = montage_bipolaire(U, noms)
    except ValueError as erreur:
        B = lire_bipolaire(raw)
        if B is None:
            raise erreur
    n_fenetres = B.shape[1] // LONGUEUR # we cut the last <4s

    X = filtrer(decouper(B, n_fenetres)).astype(np.float32)

    return {
        "X": X,
        "debuts": np.arange(n_fenetres) * DUREE_FENETRE,  
        "plates": fenetres_plates(X),
        "secondes_signal": B.shape[1] / FS,
    }


def pretraiter_fichier(fichier: Path | str) -> dict:
    raw = mne.io.read_raw_edf(fichier, preload=True, verbose="error")
    return pretraiter_raw(raw)


if __name__ == "__main__":
    import sys

    r = pretraiter_fichier(sys.argv[1])
    X = r["X"]
    print(f"Fichier {sys.argv[1]}")
    print(f"  durée signal      : {r['secondes_signal']:.0f} s")
    print(f"  X                 : {X.shape}  (fenêtres, voies, échantillons)")
    print(f"  amplitude typique : {np.median(X.std(axis=-1)):.1f} µV")
    print(f"  fenêtres plates   : {r['plates'].sum()}")
