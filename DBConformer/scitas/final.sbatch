#!/bin/bash
# Here, we do, (after we verified the performance of the model!)  the final training on the 40 NICU babies (without any test babies),
# in order to get the weights before going toward SzCore. (around 25 min)
# The weights are kept on the cluster in: models/dbconformer_nicu_final.pt 
# Run from DBConformer/ :   sbatch scitas/final.sbatch

# Slurm settings: these #SBATCH lines are NOT comments, sbatch reads them.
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
