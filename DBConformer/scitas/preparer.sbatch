#!/bin/bash
# We pretreat the 40 babies to get a data format that the model accept as an input: data/processed/nicu/bebe_N.npz
# Once again, run it from DBConformer/ :   sbatch scitas/preparer.sbatch

# Slurm settings: these #SBATCH lines are NOT comments, sbatch reads them.
#SBATCH --job-name=dbc_preparer
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

module purge
module load gcc python
source "$HOME/venvs/dbconformer/bin/activate"
python3 -m src.preparer_donnees
