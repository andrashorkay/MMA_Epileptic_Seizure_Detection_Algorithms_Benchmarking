#!/bin/bash
# Job 3 : le LOSO complet, réparti en 40 petits jobs (un par bébé test), qui tournent en parallèle.
# Chaque job écrit son propre fichier results/loso_<NOM>_b<bébé>.csv.
#
# Envoyer depuis DBConformer/ (graine 1 d'abord) :
#     sbatch --array=0-39 scitas/loso.sbatch
# Autre graine :
#     GRAINE=2 sbatch --array=0-39 scitas/loso.sbatch
# Score final, une fois les jobs finis :
#     python3 -m src.resumer_resultats "results/loso_reference_b*.csv"
#
# --time : test de vitesse sur L40S = 7 s par époque -> 200 époques ≈ 25 min ; 1 h laisse une marge.
#SBATCH --job-name=dbc_loso
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out

BEBES=(1 4 5 7 9 11 13 14 15 16 17 19 20 21 22 25 31 34 36 38 39 40 41 44 47 50 51 52 62 63 66 67 69 71 73 75 76 77 78 79)
BEBE=${BEBES[$SLURM_ARRAY_TASK_ID]}
GRAINE=${GRAINE:-1}
NOM=${NOM:-reference}

module purge
module load gcc python
source "$HOME/venvs/dbconformer/bin/activate"
python3 -m src.entrainement_loso --bebes-test "$BEBE" --graines "$GRAINE" \
        --nom "${NOM}_b${BEBE}" --appareil cuda
