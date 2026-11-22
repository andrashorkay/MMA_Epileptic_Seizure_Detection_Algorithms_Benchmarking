"""Premier regard sur un EEG NICU : le bébé n°1 (eeg1.edf).

Lancer depuis le dossier DBConformer/ :
    python3 notebooks/01_regarder_eeg1.py

Produit : reports/figures/eeg1_crise_vs_normal.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
NICU = RACINE / "data/raw/nicu"
SORTIE = RACINE / "reports/figures/eeg1_crise_vs_normal.png"

FS = 256  # échantillons par seconde

# --- 1. Lire le signal ---------------------------------------------------
# raw contient une matrice 21 x 1 790 208 (21 voies, 6993 s x 256 Hz).
raw = mne.io.read_raw_edf(NICU / "eeg1.edf", preload=True, verbose="error")
raw.filter(0.5, 50, verbose="error")  # enlève la dérive lente et le bruit rapide
U = raw.get_data() * 1e6               # en microvolts
nom = [c.replace("EEG ", "").replace("-REF", "") for c in raw.ch_names]

def voie(a, b):
    """Voie bipolaire a-b = différence de deux électrodes voisines."""
    return U[nom.index(a)] - U[nom.index(b)]

PAIRES = [("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
          ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1")]

# --- 2. Lire les annotations (1 ligne = 1 seconde, 1 = crise) -----------
experts = [pd.read_csv(NICU / f)["1"].dropna().values
           for f in ("annotations_2017_A_fixed.csv",
                     "annotations_2017_B.csv",
                     "annotations_2017_C.csv")]
vote = sum(experts) >= 2  # vote majoritaire : au moins 2 experts sur 3

# --- 3. Figure -----------------------------------------------------------
CRISE = 370   # seconde de début : au milieu d'une crise (316 s -> 448 s)
NORMAL = 2700  # seconde de début : loin de toute crise
# Attention : le signal est PLAT (électrodes débranchées ?) aux minutes 23-25
# et 30-40 (≈ 1380-1560 s et 1800-2460 s) : ne pas choisir de fenêtre là.
DUREE = 10

fig = plt.figure(figsize=(14, 9))
grille = fig.add_gridspec(2, 2, height_ratios=[4, 1])

for col, (debut, titre) in enumerate([(NORMAL, "PAS de crise"),
                                      (CRISE, "PENDANT une crise")]):
    ax = fig.add_subplot(grille[0, col])
    t = np.arange(debut * FS, (debut + DUREE) * FS)
    for k, (a, b) in enumerate(PAIRES):
        ax.plot(t / FS, voie(a, b)[t] - k * 150, lw=0.6, color="k")
    ax.set_yticks([-k * 150 for k in range(len(PAIRES))])
    ax.set_yticklabels([f"{a}-{b}" for a, b in PAIRES])
    ax.set_xlabel("temps (s)")
    ax.set_title(f"Bébé 1, {debut}-{debut + DUREE} s : {titre}")
    ax.set_ylim(-len(PAIRES) * 150, 150)

ax = fig.add_subplot(grille[1, :])
temps = np.arange(len(vote))
for i, e in enumerate(experts):
    ax.fill_between(temps, i, i + 0.8 * e, step="post", color="tab:blue")
ax.fill_between(temps, 3.2, 3.2 + 0.8 * vote, step="post", color="tab:red")
for debut in (NORMAL, CRISE):
    ax.axvspan(debut, debut + DUREE, color="orange", alpha=0.6)
ax.set_yticks([0.4, 1.4, 2.4, 3.6])
ax.set_yticklabels(["expert A", "expert B", "expert C", "vote"])
ax.set_xlabel("temps (s) — tout l'enregistrement (≈ 1 h 56)")
ax.set_title("Annotations : bleu/rouge = crise ; orange = les deux fenêtres affichées")

fig.tight_layout()
SORTIE.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(SORTIE, dpi=120)
print("Figure enregistrée :", SORTIE)
