#!/bin/bash
# Job 2 : un seul pli (bébé test 1), 3 époques, pour vérifier que le GPU marche
# et mesurer le temps d'une époque (regarder la colonne « minutes » du CSV).
# Envoyer depuis DBConformer/ :   sbatch scitas/test_vitesse.sbatch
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
