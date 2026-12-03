# Visualization of what has been done during the preprocessing of baby 1
# return the figure: reports/figures/eeg1_fenetres.png
# to run from DBConformer/ : python3 notebooks/02_verifier_pretraitement.py

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src.nicu_preprocessing import PAIRES_BIPOLAIRES, pretraiter_bebe  # noqa: E402

r = pretraiter_bebe(1)
X, y, plates = r["X"], r["y"], r["plates"]

# window i = seconds [4i, 4i+4[ (we show three) :
exemples = [
    (675, "pas de crise (2700-2704 s)"),
    (93, "crise (372-376 s)"),
    (500, "plate (2000-2004 s)"),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharey=True)
t = np.arange(1024) / 256
for ax, (i, titre) in zip(axes, exemples):
    for k in range(18):
        ax.plot(t, X[i, k] - k * 100, lw=0.5, color="k")
    ax.set_title(f"fenêtre {i} : {titre}\ny = {y[i]}, plate = {plates[i]}")
    ax.set_xlabel("temps dans la fenêtre (s)")
axes[0].set_yticks([-k * 100 for k in range(18)])
axes[0].set_yticklabels([f"{a}-{b}" for a, b in PAIRES_BIPOLAIRES])
axes[0].set_ylim(-18 * 100, 100)
fig.tight_layout()

sortie = RACINE / "reports/figures/eeg1_fenetres.png"
fig.savefig(sortie, dpi=110)
print("Figure enregistrée :", sortie)
print("Fenêtres plates étiquetées crise :", int((plates & (y == 1)).sum()))
