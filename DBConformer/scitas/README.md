# Lancer le LOSO sur le cluster SCITAS (Kuma)

Kuma est le cluster GPU de SCITAS ; Jed n'a que des CPU. On fait tout sur **Kuma**.

Principe : on ne lance pas les calculs directement. On écrit un petit fichier `.sbatch`
(« lance telle commande, sur 1 GPU, pendant au plus X heures »), on l'envoie avec `sbatch`,
et le gestionnaire **Slurm** l'exécute dès qu'une machine est libre. Ce qui s'affiche
d'habitude dans le terminal est écrit dans `logs/`.

## 0. Sur ton Mac : mettre le code sur GitHub

Le cluster récupère le code par `git clone`. Il faut donc commiter et pousser, entre autres :
`src/entrainement_loso.py`, `src/preparer_donnees.py`, `src/resumer_resultats.py`,
`tests/test_entrainement_loso.py`, `requirements.txt`, `scitas/`, `logs/.gitkeep`, `.gitignore`.

## 1. Se connecter et récupérer le code (une fois)

```bash
ssh <gaspar>@kuma.hpc.epfl.ch
mkdir -p /work/cs-433/$USER
cd /work/cs-433/$USER
git clone https://github.com/andrashorkay/MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking.git
cd MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/DBConformer
```

Toutes les commandes suivantes se lancent depuis ce dossier `DBConformer/`.
Pour récupérer plus tard une nouvelle version du code : `git pull`.

## 2. Installer Python et les librairies (une fois, ~10 min)

```bash
bash scitas/installer_env.sh
```

Crée un environnement dans `~/venvs/dbconformer` et y installe `requirements.txt`.

## 3. Télécharger les données NICU (une fois, ~3 Go)

```bash
bash scitas/telecharger_nicu.sh
```

Télécharge depuis Zenodo les 4 fichiers CSV et les 40 EEG dans `data/raw/nicu/`.
Si la connexion coupe, relancer : les fichiers déjà là sont sautés.

## 4. Prétraiter (job court)

```bash
sbatch scitas/preparer.sbatch
```

## 5. Test de vitesse (job court)

```bash
sbatch scitas/test_vitesse.sbatch
```

Entraîne un seul pli pendant 3 époques. Dans `results/loso_test_vitesse.csv`, la colonne
`minutes` donne le temps du pli : temps d'une époque ≈ minutes / 3. Pour 200 époques :
× 200. Mettre cette durée (plus ~30 % de marge) dans la ligne `#SBATCH --time` de
`scitas/loso.sbatch`.

## 6. Le LOSO complet

```bash
sbatch --array=0-39 scitas/loso.sbatch
```

40 jobs (un par bébé test), graine 1, 200 époques. Pour une autre graine :
`GRAINE=2 sbatch --array=0-39 scitas/loso.sbatch`.

Quand tout est fini :

```bash
python3 -m src.resumer_resultats "results/loso_reference_b*.csv"
```

(après `source ~/venvs/dbconformer/bin/activate`).

## 7. L'entraînement final (poids pour SzCORE)

```bash
sbatch scitas/final.sbatch
```

Un seul job (~25 min) : un modèle entraîné sur les 40 bébés, mêmes réglages que le LOSO,
graine 1. Les poids sont écrits dans `models/dbconformer_nicu_final.pt` (~1 Mo).
À la fin du log (`logs/dbc_final_<numéro>.out`), les « scores sur l'entraînement » servent
seulement de contrôle (le modèle a bien appris) ; ce n'est pas une mesure de performance.

Depuis ton Mac, pour rapatrier les poids (depuis `DBConformer/`) :

```bash
scp "<gaspar>@kuma.hpc.epfl.ch:<chemin de DBConformer>/models/dbconformer_nicu_final.pt" models/
```

## Commandes utiles

| Commande | Ce qu'elle fait |
|---|---|
| `squeue -u $USER` | mes jobs : en attente (PD) ou en cours (R) |
| `scancel <numéro>` | annule un job |
| `cat logs/<fichier>.out` | ce que le job a affiché |
| `tail -f logs/<fichier>.out` | suivre un job en direct (Ctrl+C pour sortir) |

Depuis ton Mac, pour rapatrier les résultats :

```bash
scp "<gaspar>@kuma.hpc.epfl.ch:/work/cs-433/<gaspar>/MMA_Epileptic_Seizure_Detection_Algorithms_Benchmarking/DBConformer/results/*.csv" results/
```

## Points non vérifiés (à corriger si une erreur apparaît)

- La ligne `#SBATCH --gres=gpu:1` : la doc SCITAS ne donne pas d'exemple GPU pour Kuma.
- `module load gcc python` : noms tirés de la doc ; vérifier avec `module avail` si besoin.
- Compte et QOS : `--account=cs-433` et `--qos=academic` (vérifiés avec `sacctmgr show assoc user=$USER`).
