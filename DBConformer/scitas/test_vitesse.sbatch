#!/bin/bash
# Here, we just run a test to look at how long the performance eval and training might take
# we use only 3 epochs and 1 test baby 
# run from: DBConformer/ :   sbatch scitas/test_vitesse.sbatch

# Slurm settings: these #SBATCH lines are NOT comments, sbatch reads them.
#SBATCH --job-name=dbc_vitesse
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
nvidia-smi
python3 -m src.entrainement_loso --bebes-test 1 --graines 1 --epoques 3 --afficher-tous 1 \
        --nom test_vitesse --appareil cuda
