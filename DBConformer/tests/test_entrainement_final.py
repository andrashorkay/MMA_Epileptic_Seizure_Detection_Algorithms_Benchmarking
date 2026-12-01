"""Test de l'entraînement final, sur de fausses données (pas besoin des vrais EEG).

Lancer depuis DBConformer/ : python3 -m pytest tests -v
"""
import torch

from src.entrainement_final import charger_modele, entrainer_final, lire_arguments
from tests.test_entrainement_loso import faux_bebes


def test_les_poids_sauvegardes_redonnent_le_meme_modele(tmp_path):
    faux_bebes(tmp_path)
    sortie = tmp_path / "modele.pt"
    entrainer_final(lire_arguments([
        "--epoques", "1", "--batch", "8", "--appareil", "cpu",
        "--donnees", str(tmp_path), "--sortie", str(sortie)]))
    assert sortie.exists()

    modele, infos = charger_modele(sortie)
    assert infos["bebes"] == [1, 2, 3] and infos["n_fenetres"] == 72

    # Deux relectures du fichier donnent exactement les mêmes prédictions
    autre, _ = charger_modele(sortie)
    x = torch.randn(4, 18, 1024)
    with torch.no_grad():
        assert torch.equal(modele(x), autre(x))
