"""Regroupe plusieurs fichiers de résultats LOSO et affiche le score final.

Sur le cluster, chaque job écrit son propre CSV (un par bébé test), par exemple
results/loso_reference_b1.csv, results/loso_reference_b4.csv, ...
Ce script les lit tous et fait la moyenne comme pour un seul fichier.

Lancer depuis DBConformer/ :
    python3 -m src.resumer_resultats "results/loso_reference_b*.csv"
"""
import glob
import sys

from src.entrainement_loso import resumer

if __name__ == "__main__":
    motif = sys.argv[1] if len(sys.argv) > 1 else "results/loso_*.csv"
    fichiers = sorted(glob.glob(motif))
    if not fichiers:
        sys.exit(f"Aucun fichier ne correspond à {motif}")
    print(f"{len(fichiers)} fichier(s) lus")
    resumer(fichiers)
