# Puts together multiple LOSO results to show the final score (takes an empirical mean)
# Lancer depuis DBConformer/ :
   # python3 -m src.resumer_resultats "results/loso_reference_b*.csv"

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
