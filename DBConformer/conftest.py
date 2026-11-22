"""Fait en sorte que `import src...` désigne DBConformer/src, même si pytest est lancé
depuis la racine du dépôt (où il existe un autre dossier src/ à nos camarades)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
