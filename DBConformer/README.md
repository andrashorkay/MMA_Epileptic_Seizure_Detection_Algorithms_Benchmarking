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
| `python3 -m src.model` | affiche le nombre de paramètres du modèle |
| `python3 -m src.preparer_donnees` | prétraite tous les bébés présents → `data/processed/nicu/bebe_N.npz` |
| `python3 -m src.entrainement_loso --epoques 2 --graines 1 --nom essai_local` | essai LOSO rapide |
| `python3 -m src.entrainement_loso --nom complet` | protocole complet (39/40 plis × 5 graines × 200 époques) → `results/loso_complet.csv` |
| `python3 -m pytest tests -v` | lance les tests |
| `python3 -m src.resumer_resultats "results/loso_reference_b*.csv"` | regroupe plusieurs CSV de résultats et affiche le score final |
| `python3 -m src.entrainement_final --epoques 1 --sortie models/essai.pt` | essai local de l'entraînement final (un modèle sur tous les bébés, poids sauvegardés) |
| `python3 -m src.entrainement_final` | entraînement final complet → `models/dbconformer_nicu_final.pt` (poids pour SzCORE) |

Pour le cluster SCITAS : voir `scitas/README.md`.

Dépendances : `numpy`, `pandas`, `scipy`, `matplotlib`, `mne`, `torch`, `scikit-learn`, `pytest`.

## Documents utiles

- `reports/dbconformer_nicu_protocol.md` — fiche du protocole NICU à reproduire, avec sources.
- `reports/dbconformer_notes.md` — pourquoi DBConformer, format des données, fonctionnement du modèle.
