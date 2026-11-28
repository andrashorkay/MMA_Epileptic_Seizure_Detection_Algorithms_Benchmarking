"""Tests de la boucle LOSO, sur de fausses données (pas besoin des vrais EEG).

Lancer depuis DBConformer/ : python3 -m pytest tests -v
"""
import numpy as np
import pandas as pd

from src.entrainement_loso import charger_bebes, lancer_loso, lire_arguments, metriques, separer


def faux_bebes(dossier, bebes=(1, 2, 3), n=24):
    # Écrit des bébés factices bebe_N.npz : n fenêtres de bruit, un quart en crise
    rng = np.random.default_rng(0)
    for b in bebes:
        y = np.zeros(n, dtype=int)
        y[: n // 4] = 1
        plates = np.zeros(n, dtype=bool)
        plates[-2:] = True
        X = rng.standard_normal((n, 18, 1024)).astype(np.float32)
        np.savez(dossier / f"bebe_{b}.npz", X=X, y=y, plates=plates)


def test_le_bebe_test_n_est_jamais_dans_l_entrainement():
    qui = np.array([1, 1, 2, 2, 2, 3])
    train, test = separer(qui, 2)
    assert set(qui[test]) == {2}
    assert 2 not in set(qui[train])
    assert (train ^ test).all()  # chaque fenêtre est dans exactement un des deux


def test_charger_et_retirer_les_plates(tmp_path):
    faux_bebes(tmp_path)
    X, y, qui = charger_bebes(tmp_path)
    assert X.shape == (72, 18, 1024) and len(y) == len(qui) == 72
    X2, _, _ = charger_bebes(tmp_path, sans_plates=True)
    assert len(X2) == 72 - 3 * 2


def test_metriques_cas_simple():
    y = np.array([0, 0, 0, 1])
    parfait = metriques(y, np.array([0.1, 0.2, 0.3, 0.9]))
    assert parfait == {"auc": 100, "f1_pondere": 100, "f1_binaire": 100, "bca": 100}
    tout_normal = metriques(y, np.array([0.1, 0.1, 0.1, 0.1]))
    assert tout_normal["f1_binaire"] == 0 and tout_normal["bca"] == 50


def test_boucle_complete_et_reprise(tmp_path):
    (tmp_path / "donnees").mkdir()
    faux_bebes(tmp_path / "donnees")
    args = lire_arguments(["--epoques", "1", "--batch", "8", "--graines", "1", "--nom", "t",
                           "--appareil", "cpu",
                           "--donnees", str(tmp_path / "donnees"),
                           "--dossier-resultats", str(tmp_path / "res")])
    fichier = lancer_loso(args)
    r = pd.read_csv(fichier)
    assert sorted(r["bebe_test"]) == [1, 2, 3]  # un pli par bébé
    assert (r["n_test"] == 24).all()

    lancer_loso(args)  # relancer ne refait pas les plis déjà faits
    assert len(pd.read_csv(fichier)) == 3
