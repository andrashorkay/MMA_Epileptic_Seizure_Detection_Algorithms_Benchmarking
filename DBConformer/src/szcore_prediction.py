# Assembly step (Step 1 toward having intervals rather than 4s windows as an output): 
# we run the trained model (we take our saved weight of the NICU training) on every 4 s window of one SzCORE recording
#(so the input is a SzCORE .edf file + the trained weights)
# and we return the starting time point of each window in seconds as well as the 
# probability of seizure in each of them

# Run (the main) from DBConformer/ :
#     python3 -m src.szcore_prediction path/to/file_eeg.edf


from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.entrainement_final import FICHIER_POIDS, charger_modele
from src.entrainement_loso import predire
from src.nicu_preprocessing import RACINE
from src.szcore_lecture import pretraiter_fichier, pretraiter_raw


def predire_windows(modele, r: dict, appareil="cpu") -> dict:
    # r = output of pretraiter_raw / pretraiter_fichier 
    probas = predire(modele, torch.from_numpy(r["X"]), appareil) if len(r["X"]) else np.zeros(0)
    return {"debuts": r["debuts"], "probas": probas, "plates": r["plates"],
            "secondes_signal": r["secondes_signal"]}


def predire_raw(modele, raw, appareil="cpu") -> dict:
    return predire_windows(modele, pretraiter_raw(raw), appareil)


def predire_fichier(modele, fichier, appareil="cpu") -> dict:
    return predire_windows(modele, pretraiter_fichier(fichier), appareil)


def lire_crises_tsv(fichier_edf: Path) -> list[tuple[float, float]]:
    # Doctors' seizures
    tsv = Path(str(fichier_edf).replace("_eeg.edf", "_events.tsv"))
    if not tsv.exists():
        return []
    ev = pd.read_csv(tsv, sep="\t")
    ev = ev[ev["eventType"].astype(str).str.startswith("sz")]
    return [(o, o + d) for o, d in zip(ev["onset"], ev["duration"])]


def dessiner(res: dict, crises, sortie: Path, titre: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3))
    for k, (a, b) in enumerate(crises):
        ax.axvspan(a, b, color="tab:red", alpha=0.2, label="crise (médecins)" if k == 0 else None)
    ax.plot(res["debuts"] + 2, res["probas"], lw=0.8, label="proba modèle")  # +2 = middle of window
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("proba crise")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(titre, fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=150)
    plt.close(fig)


# We check the result on one of the Siena recording (this checks that the fcts of both szcore_lecture and this file work well)
# gives a figure: reports/figures/proba_…png

if __name__ == "__main__":
    import sys

    fichier = Path(sys.argv[1])
    modele, infos = charger_modele(FICHIER_POIDS)
    res = predire_fichier(modele, fichier)
    p, t = res["probas"], res["debuts"]
    crises = lire_crises_tsv(fichier)

    print(f"Fichier {fichier.name} : {len(p)} fenêtres")
    print(f"  proba médiane      : {np.median(p):.3f}")
    print(f"  fenêtres > 0.5     : {(p > 0.5).sum()}")
    for a, b in crises:
        dedans = (t + 4 > a) & (t < b)  # windows touching the seizure
        print(f"  crise {a:.0f}-{b:.0f} s : proba moyenne dedans {p[dedans].mean():.3f}, "
              f"dehors {p[~dedans].mean():.3f}")

    figure = RACINE / "reports" / "figures" / f"proba_{fichier.stem}.png"
    dessiner(res, crises, figure, fichier.stem)
    print(f"  figure : {figure}")
