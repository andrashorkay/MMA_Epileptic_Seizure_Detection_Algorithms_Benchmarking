#!/bin/bash
# Crée l'environnement Python (une seule fois), sur le nœud de connexion de Kuma.
# Lancer depuis DBConformer/ :   bash scitas/installer_env.sh
set -e
module purge
module load gcc python
python3 -m venv "$HOME/venvs/dbconformer"
source "$HOME/venvs/dbconformer/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt
python3 -c "import torch; print('torch', torch.__version__, '- CUDA compilé :', torch.version.cuda)"
echo "Environnement prêt : $HOME/venvs/dbconformer"
