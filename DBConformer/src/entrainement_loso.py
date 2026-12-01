"""Training with the LOSO (Leave-One-Subject-Out) (comme dans le paper)
avec les mêmes réglages que dans le paper (Adam, lr 1e-3, batch 512, 200 époques). 
Les data doivent d'abord être préparées avec
`python3 -m src.preparer_donnees`.

Lancer depuis le dossier DBConformer/ :
    # essai rapide en local
    python3 -m src.entrainement_loso --epoques 2 --graines 1 --nom essai_local
    # protocole complet (sur le RCP)
    python3 -m src.entrainement_loso --nom complet      (le nom donne le nom à la table qui va être rendue)
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.model import DBConformer
from src.nicu_preprocessing import RACINE
from src.preparer_donnees import DOSSIER_PRETRAITE

DOSSIER_RESULTATS = RACINE / "results"


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def charger_bebes(dossier: Path = DOSSIER_PRETRAITE, bebes=None, sans_plates=False):
    """Charge les bébés préparés et les met bout à bout.

    Renvoie X (N, 18, 1024), y (N,) et qui (N,) : le numéro du bébé de chaque fenêtre.
    """
    if bebes is None:
        bebes = sorted(int(f.stem.split("_")[1]) for f in dossier.glob("bebe_*.npz"))
    if not bebes:
        raise FileNotFoundError(f"Aucun bébé préparé dans {dossier}")
    Xs, ys, qui = [], [], []
    for bebe in bebes:
        d = np.load(dossier / f"bebe_{bebe}.npz")
        garder = ~d["plates"] if sans_plates else np.ones(len(d["y"]), dtype=bool)
        Xs.append(d["X"][garder])
        ys.append(d["y"][garder])
        qui.append(np.full(garder.sum(), bebe))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(qui)


def separer(qui: np.ndarray, bebe_test: int):
    """Masques booléens : entraînement = tous les autres bébés, test = bebe_test."""
    test = qui == bebe_test
    return ~test, test


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def metriques(y_vrai, proba_crise):
    """Scores en %, comme dans le papier. Décision = proba > 0,5 (= argmax).

    On calcule les deux F1 car le papier est ambigu (pondéré dans le texte,
    binaire dans le supplément).
    """
    y_pred = (proba_crise > 0.5).astype(int)
    deux_classes = len(np.unique(y_vrai)) == 2
    return {
        "auc": 100 * roc_auc_score(y_vrai, proba_crise) if deux_classes else np.nan,
        "f1_pondere": 100 * f1_score(y_vrai, y_pred, average="weighted", zero_division=0),
        "f1_binaire": 100 * f1_score(y_vrai, y_pred, pos_label=1, zero_division=0),
        "bca": 100 * balanced_accuracy_score(y_vrai, y_pred),
    }


# ---------------------------------------------------------------------------
# Entraînement d'un pli
# ---------------------------------------------------------------------------
def fixer_graine(graine: int):
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    torch.cuda.manual_seed_all(graine)


@torch.no_grad()
def predire(modele, X, appareil, taille_lot=1024):
    modele.eval()
    probas = []
    for i in range(0, len(X), taille_lot):
        xb = X[i:i + taille_lot].to(appareil)
        probas.append(F.softmax(modele(xb), dim=1)[:, 1].cpu())
    return torch.cat(probas).numpy()


def entrainer_un_pli(X_train, y_train, X_test, y_test, args, appareil):
    """Entraîne un modèle neuf sur (X_train, y_train) et le note sur (X_test, y_test)."""
    modele = entrainer(X_train, y_train, args, appareil)
    # Évaluation avec le modèle de la dernière époque (pas d'early stopping)
    proba = predire(modele, X_test, appareil)
    return metriques(y_test.numpy(), proba)


def entrainer(X_train, y_train, args, appareil):
    """Entraîne un modèle neuf sur (X_train, y_train) et le renvoie.

    Utilisé par le LOSO (un modèle par pli) et par l'entraînement final (src/entrainement_final.py).
    """
    modele = DBConformer(n_voies=X_train.shape[1], n_echantillons=X_train.shape[2]).to(appareil)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=args.lr)
    poids_classes = torch.tensor([1.0, args.poids_crise], device=appareil)

    n = len(y_train)
    n_lots = n // args.batch  # on jette le dernier lot incomplet, comme leur code
    if n_lots == 0:
        raise ValueError(f"Pas assez de fenêtres ({n}) pour un lot de {args.batch}")

    for epoque in range(1, args.epoques + 1):
        modele.train()
        ordre = torch.randperm(n)  # mélange à chaque époque
        perte_totale = 0.0
        for k in range(n_lots):
            idx = ordre[k * args.batch:(k + 1) * args.batch]
            xb, yb = X_train[idx].to(appareil), y_train[idx].to(appareil)
            perte = F.cross_entropy(modele(xb), yb, weight=poids_classes)
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()
            perte_totale += perte.item()
        if epoque == 1 or epoque % args.afficher_tous == 0 or epoque == args.epoques:
            print(f"    époque {epoque:3d}/{args.epoques}  perte {perte_totale / n_lots:.4f}",
                  flush=True)
    return modele


# ---------------------------------------------------------------------------
# Boucle LOSO complète
# ---------------------------------------------------------------------------
def lancer_loso(args):
    appareil = torch.device(args.appareil if args.appareil != "auto"
                            else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    X, y, qui = charger_bebes(Path(args.donnees), args.bebes, args.sans_plates)
    X, y = torch.from_numpy(X), torch.from_numpy(y).long()
    bebes = sorted(np.unique(qui).tolist())
    bebes_test = args.bebes_test or bebes
    print(f"{len(bebes)} bébés, {len(y)} fenêtres ({int(y.sum())} en crise), appareil : {appareil}")

    fichier = Path(args.dossier_resultats) / f"loso_{args.nom}.csv"
    fichier.parent.mkdir(parents=True, exist_ok=True)
    deja_faits = set()
    if fichier.exists():
        ancien = pd.read_csv(fichier)
        deja_faits = set(zip(ancien["graine"], ancien["bebe_test"]))

    for graine in args.graines:
        for bebe in bebes_test:
            if (graine, bebe) in deja_faits:
                print(f"graine {graine}, bébé {bebe} : déjà fait, sauté")
                continue
            print(f"graine {graine}, bébé test {bebe}", flush=True)
            fixer_graine(graine)
            train, test = separer(qui, bebe)
            debut = time.time()
            scores = entrainer_un_pli(X[train], y[train], X[test], y[test], args, appareil)
            ligne = {"graine": graine, "bebe_test": bebe,
                     "n_test": int(test.sum()), "n_crise_test": int(y[test].sum()),
                     **scores, "minutes": (time.time() - debut) / 60}
            print("    " + ", ".join(f"{k} {v:.2f}" for k, v in scores.items()), flush=True)
            pd.DataFrame([ligne]).to_csv(fichier, mode="a", header=not fichier.exists(), index=False)

    resumer(fichier)
    return fichier


def resumer(fichiers):
    """Moyenne sur les bébés pour chaque graine, puis moyenne et écart-type sur les graines.

    `fichiers` : un CSV, ou une liste de CSV (par ex. un par job sur le cluster).
    """
    if isinstance(fichiers, (str, Path)):
        fichiers = [fichiers]
    r = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)
    cols = ["auc", "f1_pondere", "f1_binaire", "bca"]
    par_graine = r.groupby("graine")[cols].mean()
    print("\nMoyenne sur les bébés, par graine :")
    print(par_graine.round(2).to_string())
    print("\nFinal (moyenne ± écart-type sur les graines) :")
    for c in cols:
        print(f"  {c:11s} {par_graine[c].mean():6.2f} ± {par_graine[c].std(ddof=0):.2f}")
    print("Cible du papier : AUC 72.08, F1 79.23, BCA 65.21")
    return par_graine


def lire_arguments(liste=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nom", default="essai", help="nom du fichier de résultats results/loso_<nom>.csv")
    p.add_argument("--epoques", type=int, default=200)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--graines", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--bebes", type=int, nargs="+", default=None,
                   help="bébés utilisés (défaut : tous ceux préparés)")
    p.add_argument("--bebes-test", type=int, nargs="+", default=None,
                   help="ne faire que ces plis (utile pour répartir le travail sur plusieurs jobs)")
    p.add_argument("--poids-crise", type=float, default=1.0,
                   help="poids de la classe crise dans la perte (1 = comme leur code)")
    p.add_argument("--sans-plates", action="store_true", help="retirer les fenêtres plates")
    p.add_argument("--appareil", default="auto", help="auto, cpu ou cuda")
    p.add_argument("--afficher-tous", type=int, default=10, help="afficher la perte toutes les N époques")
    p.add_argument("--donnees", default=str(DOSSIER_PRETRAITE))
    p.add_argument("--dossier-resultats", default=str(DOSSIER_RESULTATS))
    return p.parse_args(liste)


if __name__ == "__main__":
    lancer_loso(lire_arguments())
