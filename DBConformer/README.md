# DBConformer — réimplémentation et évaluation SzCORE

Tout ce qui concerne DBConformer (Wang et al., IEEE JBHI 2026) est dans ce dossier,
séparé du travail sur les autres algorithmes du dépôt.

## Plan

1. Réimplémenter DBConformer et l'entraîner sur NICU (protocole LOSO du papier) ; retrouver leurs scores.
2. Adapter le data loader au format SzCORE.
3. Évaluer sur un dataset SzCORE.
4. (Optionnel) Convertir NICU en BIDS.

## Organisation

```
DBConformer/
├── data/raw/nicu/     données NICU (Zenodo 4940267) — ignorées par git, à télécharger
├── src/               code (prétraitement, modèle, entraînement)
├── tests/             tests automatiques
├── notebooks/         scripts d'exploration et de vérification visuelle
├── reports/           notes, fiche de protocole, brouillons LaTeX, figures
├── results/           résultats d'entraînement
└── configs/           fichiers de configuration
```

## Commandes (à lancer depuis `DBConformer/`)

| Commande | Ce qu'elle fait |
|---|---|
| `python3 -m src.nicu_preprocessing 1` | prétraite le bébé 1 et affiche les tailles de X et y |
| `python3 notebooks/01_regarder_eeg1.py` | figure : signal brut, crise vs pas crise |
| `python3 notebooks/02_verifier_pretraitement.py` | figure : 3 fenêtres prétraitées |
| `python3 -m pytest tests -v` | lance les tests |

Dépendances : `numpy`, `pandas`, `scipy`, `matplotlib`, `mne`, `pytest`.

## Documents utiles

- `reports/dbconformer_nicu_protocol.md` — fiche du protocole NICU à reproduire, avec sources.
- `reports/dbconformer_notes.md` — pourquoi DBConformer, format des données, fonctionnement du modèle.
