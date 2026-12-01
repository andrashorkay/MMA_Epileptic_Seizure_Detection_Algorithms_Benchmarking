#!/bin/bash
# Job 4 : entraînement final sur les 40 bébés NICU, on garde les poids (pour SzCORE).
# Écrit models/dbconformer_nicu_final.pt (~25 min sur L40S).
# Envoyer depuis DBConformer/ :   sbatch scitas/final.sbatch
#SBATCH --job-name=dbc_final
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

module purge
module load gcc python
source "$HOME/venvs/dbconformer/bin/activate"
python3 -m src.entrainement_final --graine 1 --appareil cuda
