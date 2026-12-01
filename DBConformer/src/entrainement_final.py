"""Entraînement final : UN modèle sur TOUS les bébés NICU préparés, et on GARDE ses poids.

Contrairement au LOSO (qui sert à évaluer la méthode, et jette ses modèles), ici on
n'a pas de bébé test : on entraîne avec les mêmes réglages que le LOSO (Adam, lr 1e-3,
batch 512, 200 époques, modèle de la dernière époque) et on sauvegarde le modèle.
Ces poids serviront pour l'évaluation sur SzCORE.

Lancer depuis le dossier DBConformer/ :
    # essai rapide en local
    python3 -m src.entrainement_final --epoques 1 --sortie models/essai.pt
    # le vrai (sur le cluster) : sbatch scitas/final.sbatch
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.entrainement_loso import charger_bebes, entrainer, fixer_graine, metriques, predire
from src.model import DBConformer
from src.nicu_preprocessing import RACINE
from src.preparer_donnees import DOSSIER_PRETRAITE

FICHIER_POIDS = RACINE / "models" / "dbconformer_nicu_final.pt"


def entrainer_final(args):
    appareil = torch.device(args.appareil if args.appareil != "auto"
                            else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    X, y, qui = charger_bebes(Path(args.donnees), args.bebes, args.sans_plates)
    bebes = sorted(np.unique(qui).tolist())
    print(f"{len(bebes)} bébés, {len(y)} fenêtres ({int(y.sum())} en crise), appareil : {appareil}")
    X, y = torch.from_numpy(X), torch.from_numpy(y).long()

    fixer_graine(args.graine)
    debut = time.time()
    modele = entrainer(X, y, args, appareil)
    minutes = (time.time() - debut) / 60

    # Scores sur les données d'entraînement elles-mêmes : seulement un contrôle que
    # l'apprentissage a marché (ce n'est PAS une mesure de performance, voir le LOSO).
    scores = metriques(y.numpy(), predire(modele, X, appareil))
    print("Scores sur l'entraînement (contrôle) : "
          + ", ".join(f"{k} {v:.2f}" for k, v in scores.items()))

    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        # les poids, ramenés sur CPU pour pouvoir les relire sur n'importe quelle machine
        "poids": {k: v.cpu() for k, v in modele.state_dict().items()},
        # de quoi reconstruire le modèle
        "n_voies": X.shape[1],
        "n_echantillons": X.shape[2],
        # la trace de comment il a été entraîné
        "infos": {"bebes": bebes, "n_fenetres": len(y), "graine": args.graine,
                  "epoques": args.epoques, "batch": args.batch, "lr": args.lr,
                  "poids_crise": args.poids_crise, "sans_plates": args.sans_plates,
                  "scores_entrainement": scores, "minutes": minutes},
    }, sortie)
    print(f"Poids sauvegardés : {sortie} ({minutes:.1f} min)")
    return sortie


def charger_modele(fichier=FICHIER_POIDS, appareil="cpu"):
    """Relit un modèle sauvegardé par entrainer_final, prêt à prédire (mode eval)."""
    sauvegarde = torch.load(fichier, map_location=appareil)
    modele = DBConformer(n_voies=sauvegarde["n_voies"], n_echantillons=sauvegarde["n_echantillons"])
    modele.load_state_dict(sauvegarde["poids"])
    return modele.to(appareil).eval(), sauvegarde["infos"]


def lire_arguments(liste=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sortie", default=str(FICHIER_POIDS), help="fichier où écrire les poids")
    p.add_argument("--graine", type=int, default=1)
    p.add_argument("--epoques", type=int, default=200)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--bebes", type=int, nargs="+", default=None,
                   help="bébés utilisés (défaut : tous ceux préparés)")
    p.add_argument("--poids-crise", type=float, default=1.0)
    p.add_argument("--sans-plates", action="store_true")
    p.add_argument("--appareil", default="auto", help="auto, cpu ou cuda")
    p.add_argument("--afficher-tous", type=int, default=10)
    p.add_argument("--donnees", default=str(DOSSIER_PRETRAITE))
    return p.parse_args(liste)


if __name__ == "__main__":
    entrainer_final(lire_arguments())
