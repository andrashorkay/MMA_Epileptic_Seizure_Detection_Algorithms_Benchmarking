#!/bin/bash
# Job 1 : prétraite les 40 bébés -> data/processed/nicu/bebe_N.npz
# Envoyer depuis DBConformer/ :   sbatch scitas/preparer.sbatch
#SBATCH --job-name=dbc_preparer
#SBATCH --partition=l40s
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

module purge
module load gcc python
source "$HOME/venvs/dbconformer/bin/activate"
python3 -m src.preparer_donnees
