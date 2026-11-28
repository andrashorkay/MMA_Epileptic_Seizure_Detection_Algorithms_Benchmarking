#!/bin/bash
# Télécharge depuis Zenodo (record 4940267) les annotations et les EEG des 40 bébés
# du consensus, directement dans DBConformer/data/raw/nicu/ sur le cluster.
# Les fichiers déjà présents sont sautés : on peut relancer sans risque.
# Lancer depuis DBConformer/ :   bash scitas/telecharger_nicu.sh
set -e
URL="https://zenodo.org/records/4940267/files"
DOSSIER="data/raw/nicu"
mkdir -p "$DOSSIER"

# Les 40 bébés dont les crises ont été annotées par les 3 experts
# (colonne « Number of Reviewers Annotating Seizure » = 3 de clinical_information.csv)
BEBES="1 4 5 7 9 11 13 14 15 16 17 19 20 21 22 25 31 34 36 38 39 40 41 44 47 50 51 52 62 63 66 67 69 71 73 75 76 77 78 79"

FICHIERS="annotations_2017_A_fixed.csv annotations_2017_B.csv annotations_2017_C.csv clinical_information.csv"
for b in $BEBES; do FICHIERS="$FICHIERS eeg$b.edf"; done

for f in $FICHIERS; do
    if [ -s "$DOSSIER/$f" ]; then
        echo "déjà là : $f"
    else
        echo "téléchargement : $f"
        curl -fL --retry 3 -o "$DOSSIER/$f.part" "$URL/$f?download=1"
        mv "$DOSSIER/$f.part" "$DOSSIER/$f"
    fi
done
echo "Terminé : $(ls "$DOSSIER"/*.edf | wc -l) fichiers EDF dans $DOSSIER"
du -sh "$DOSSIER"
