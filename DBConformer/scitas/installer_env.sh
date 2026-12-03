#!/bin/bash
# Creates the Python environment necessary to run our Code on the Kuma (SCITAS) cluster (it needs to be run only once)
# Run it from DBConformer/ :   bash scitas/installer_env.sh
set -e
module purge
module load gcc python
python3 -m venv "$HOME/venvs/dbconformer"
source "$HOME/venvs/dbconformer/bin/activate"
pip install --upgrade pip
# Le pilote NVIDIA de Kuma accepte au plus CUDA 12.6 : on prend une version de torch
# compilée pour CUDA 12.6 (la version par défaut de pip est trop récente pour le pilote).
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python3 -c "import torch; print('torch', torch.__version__, '- CUDA compilé :', torch.version.cuda)"
echo "Environnement prêt : $HOME/venvs/dbconformer"
