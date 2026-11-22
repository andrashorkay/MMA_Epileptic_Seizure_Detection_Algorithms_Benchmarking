# Fiche de reproduction — DBConformer sur NICU

But : refaire **exactement** l'expérience NICU du papier, pour vérifier que notre réimplémentation
retrouve leurs scores avant de passer à SzCORE.

## Sources et notation

Chaque ligne indique d'où vient l'information :

| Tag | Source | Où la trouver |
|---|---|---|
| **[P]** | Papier, arXiv 2506.21140 **v2** (19 sept. 2025) | https://arxiv.org/abs/2506.21140 — numéros de page de la version arXiv |
| **[S]** | Supplément | `Supplementary_Material_for_DBConformer_final.pdf` à la racine du dépôt GitHub (même contenu que le lien Google Drive du README) |
| **[C]** | Code officiel | https://github.com/wzwvv/DBConformer, commit `02cf632` (24 juil. 2026) — `fichier:ligne` |
| **[D]** | Nos données locales | `data/raw/nicu/` (Zenodo 4940267), vérifié par nous |
| **[Réf59]** | Article du dataset | Stevenson et al., *A dataset of neonatal EEG recordings with seizure annotations*, Sci. Data 6, 2019 |
| **[?]** | **Non précisé** par les auteurs | → choix à faire par nous (à documenter dans le rapport) |

---

## 1. Données

| Élément | Valeur | Source |
|---|---|---|
| Dataset | Helsinki NICU, 79 nouveau-nés à terme, 256 Hz | [P] p.7, §IV-A2 |
| Sujets utilisés | « consensus set » de **39** nouveau-nés avec crises confirmées | [P] p.7, §IV-A2 ; Table III |
| Nombre total de fenêtres | **52 534** fenêtres de 4 s | [P] p.7, Table III |
| Électrodes | 19 électrodes 10-20 (« same electrodes as CHSZ ») | [P] p.7, §IV-A2 + Table III |
| Annotations | 3 experts, résolution 1 s ; label = **vote majoritaire** des 3 | [P] p.7, §IV-A2 et §IV-A4 |
| Code de chargement NICU | **Absent du dépôt** (seuls les loaders MI existent) | [C] `utils/dataloader.py` |

⚠️ **Écart constaté sur nos données [D] :**
- `clinical_information.csv`, colonne *Number of Reviewers Annotating Seizure* = 3 → **40 bébés**, pas 39.
  Le même ensemble de 40 bébés ressort des 3 CSV d'annotations (chaque expert a annoté ≥ 1 s de crise).
- Ces 40 bébés donnent **55 157** fenêtres de 4 s, contre 52 534 dans le papier (écart 2 623).
  Aucun bébé seul n'explique l'écart (le plus proche en a 2 837).
- Hypothèses : notre fichier `annotations_2017_A_fixed.csv` est une version corrigée postérieure ;
  ou ils ont retiré des bouts de signal (artefacts, fin d'enregistrement). **→ Question à poser (§6).**

## 2. Prétraitement

| Étape | Valeur | Source |
|---|---|---|
| 1. Montage | 19 unipolaires → **18 bipolaires**, « following [59] » | [P] p.7, §IV-A4 |
| Paires bipolaires exactes | Non listées dans le papier. Montage longitudinal standard (« double banane ») probable : Fp2-F4, F4-C4, C4-P4, P4-O2, Fp1-F3, F3-C3, C3-P3, P3-O1, Fp2-F8, F8-T4, T4-T6, T6-O2, Fp1-F7, F7-T3, T3-T5, T5-O1, Fz-Cz, Cz-Pz | [?] → à confirmer dans [Réf59] |
| 2. Découpage | fenêtres de **4 s sans chevauchement** (4 × 256 = 1024 échantillons) | [P] p.7, §IV-A4 |
| 3. Filtres | notch **50 Hz** + passe-bande **0,5–50 Hz** (appliqués *après* découpage, sur chaque fenêtre) | [P] p.7, §IV-A4 |
| Type / ordre des filtres | non précisé | [?] → proposition : Butterworth ordre 4, `filtfilt` |
| Label d'une fenêtre | « majority vote of three experts » ; la règle seconde → fenêtre n'est pas donnée | [?] → proposition : vote majoritaire par seconde, puis fenêtre = crise si ≥ 2 s sur 4 sont en crise |
| Euclidean Alignment (EA) | décrit comme partie de la méthode [P] p.4, §III-B, **mais** « EA was utilized … on all MI datasets » [P] p.7, §IV-A4 → a priori **pas d'EA pour les crises** | [P] ; ⚠️ dans le code, `args.align = True` par défaut [C] `DBConformer_LOSO.py:164` |
| Normalisation d'amplitude (z-score…) | non précisée | [?] |
| Unités | µV dans nos EDF NICU | [D] (`eeg1.edf`) |

## 3. Protocole d'évaluation

| Élément | Valeur | Source |
|---|---|---|
| Scénario | **LOSO** (*Leave-One-Subject-Out*) : on entraîne sur 38 bébés, on teste sur le 39ᵉ ; on répète pour chacun | [P] p.8, §IV-C1 ; titre de la Table VI p.10 |
| Graines | 5 répétitions, graines **[1, 2, 3, 4, 5]**, moyenne reportée | [P] p.8, §IV-C3 ; [C] `DBConformer_LOSO.py` boucle `for s in [1,2,3,4,5]` |
| Ensemble de validation / early stopping | **Aucun** : le modèle évalué est celui de la **dernière époque** | [C] `DBConformer_LOSO.py:95` |
| Moyenne des scores | dans le code : score par sujet test, puis moyenne sur les sujets, puis moyenne sur les graines | [C] `DBConformer_LOSO.py` (fin du fichier) — fait pour l'accuracy MI ; supposé identique pour NICU [?] |

## 4. Entraînement et modèle

| Hyperparamètre | Valeur NICU | Source |
|---|---|---|
| Époques | 200 | [P] p.8, §IV-C3 |
| Optimiseur | Adam, lr = 1e-3 | [P] p.8, §IV-C3 ; [C] `DBConformer_LOSO.py` |
| Batch size | **512** | [P] p.8, §IV-C3 |
| Mélange des batchs | `shuffle=True, drop_last=True` | [C] `utils/utils.py:637` |
| Perte | entropie croisée, poids de classe `[1, weight]` | [C] `DBConformer_LOSO.py:63` |
| Poids de la classe crise | `weight = 1` par défaut ; valeur NICU non donnée | [C] `DBConformer_LOSO.py:122` ; [?] |
| Patch size | **128** (→ 1024 / 128 = 8 patchs) | [S] p.4, Table S6 |
| Taille d'embedding | **60** | [S] p.4, Table S6 |
| Couches / têtes Transformer temporel | 2 / 2 | [S] p.4, Table S6 |
| Couches / têtes Transformer spatial | 2 / 2 | [S] p.4, Table S6 |
| `spa_dim` | 16 | [C] `DBConformer_LOSO.py:152` (config MI ; supposé inchangé) |
| Dropout | 0,25 (args), 0,5 dans le Stem, 0,5/0,3 dans la tête | [C] `DBConformer_LOSO.py:165`, `models/DBConformer.py:73, 283, 286` |
| Options | `posemb_flag=True`, `chn_atten_flag=True`, `gate_flag=False`, `branch='all'` | [C] `DBConformer_LOSO.py` |
| ⚠️ Bug connu | `Stem.forward` retire le dernier échantillon si `data_name != 'MI1-7'` → 1023 échantillons → 7 patchs au lieu de 8 | [C] `models/DBConformer.py:81-82` → à corriger chez nous |

## 5. Métriques et cible à atteindre

| Métrique | Définition | Source |
|---|---|---|
| AUC | aire sous la courbe ROC (sans seuil) | [P] p.8, §IV-C2 ; [S] p.4, §VIII |
| F1 | ⚠️ **contradiction** : « *weighted* F1 » dans [P] p.8, §IV-C2, mais formule binaire 2TP/(2TP+FP+FN) dans [S] p.4, éq. (2). Le dépôt ne contient **aucun** code de calcul de F1 | [P] vs [S] → on calcule **les deux** |
| BCA | (sensibilité + spécificité) / 2 | [P] p.8 ; [S] p.4, éq. (3) |
| Seuil de décision | argmax du softmax (= 0,5) | [C] `utils/utils.py:258-259` |

**Cible (DBConformer, NICU, LOSO)** — [P] p.10, Table VI :

| AUC | F1 | BCA |
|---|---|---|
| **72,08** | **79,23** | **65,21** |

Pour comparaison, EEG Conformer : 71,46 / 77,43 / 64,04 ; EEGNet : 71,87 / 71,03 / 64,79.
Les écarts-types ne sont pas donnés.

**Critère de réussite proposé :** chaque métrique à **± 3 points** de la cible (moyenne sur les graines).
Avec 10 points d'écart entre EEGNet et DBConformer sur le F1, ce seuil permet encore de dire qu'on est
« au niveau DBConformer ». À valider avec J. Dan.

Remarque : un F1 de 79 % avec une BCA de 65 % colle mieux à un F1 **pondéré** (dominé par la classe
« normal », majoritaire) qu'à un F1 de la seule classe crise. C'est un indice, pas une preuve.

## 6. Questions ouvertes

À poser aux auteurs (issue GitHub ou e-mail `vivi@hust.edu.cn`) et/ou à J. Dan :

1. Quels sont les 39 bébés (nos données en donnent 40), et comment obtenir 52 534 fenêtres ?
2. Quelles sont les 18 paires bipolaires exactes ?
3. Le F1 est-il pondéré ou binaire ? Est-il calculé par sujet puis moyenné, ou sur toutes les fenêtres ?
4. Comment passe-t-on des labels par seconde au label d'une fenêtre de 4 s ?
5. Ont-ils utilisé EA, un z-score et un poids de classe pour NICU ?

En attendant les réponses, on prend les choix marqués « proposition » ci-dessus et on les
documente dans le rapport.

## 7. Coût de calcul (pour le RCP)

Protocole complet : 39 plis × 5 graines = **195 entraînements** de 200 époques sur environ 52 000 fenêtres.
Plan proposé :
1. Mini-test local sur CPU (2–3 bébés, quelques époques) : vérifier que tout tourne.
2. Sur le RCP : **1 graine × 39 plis** d'abord, pour voir si on est proche de la cible.
3. Ensuite les 5 graines, si le temps le permet.
