# Test of the preprocessing methors on the 1st baby of the NICU dataset and on built signals
# run from DBConformer/ :
# python3 -m pytest tests/test_nicu_preprocessing.py -v

import numpy as np
import pytest

from src.nicu_preprocessing import (
    FS, LONGUEUR, NICU_DIR, PAIRES_BIPOLAIRES,
    decouper, etiqueter, filtrer, montage_bipolaire, nom_electrode, pretraiter_bebe,
)

NOMS = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
        "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]


def test_montage_est_une_difference():
    U = np.random.default_rng(0).normal(size=(19, 100))
    B = montage_bipolaire(U, NOMS)
    assert B.shape == (18, 100)
    a, b = PAIRES_BIPOLAIRES[1]  # F4-C4
    np.testing.assert_allclose(B[1], U[NOMS.index(a)] - U[NOMS.index(b)])


def test_montage_ignore_la_reference():
    # Adding the same signal to every electrode doesn't change the bipolar channels.
    rng = np.random.default_rng(1)
    U = rng.normal(size=(19, 100))
    ref = rng.normal(size=100)
    np.testing.assert_allclose(montage_bipolaire(U + ref, NOMS), montage_bipolaire(U, NOMS))


def test_decouper_garde_l_ordre_du_temps():
    B = np.arange(18 * (3 * LONGUEUR + 7), dtype=float).reshape(18, -1)  
    X = decouper(B, 3)
    assert X.shape == (3, 18, LONGUEUR)
    for i in range(3):
        np.testing.assert_array_equal(X[i], B[:, i * LONGUEUR:(i + 1) * LONGUEUR])


def test_etiqueter_regle_2_secondes_sur_4():
    vote = np.array([0, 0, 0, 1,   0, 0, 1, 1,   1, 1, 1, 1])
    np.testing.assert_array_equal(etiqueter(vote, 3), [0, 1, 1])


def test_filtrer_garde_10hz_et_coupe_50hz():
    t = np.arange(LONGUEUR) / FS
    sinus10 = np.sin(2 * np.pi * 10 * t)
    sinus50 = np.sin(2 * np.pi * 50 * t)
    X = (sinus10 + sinus50)[None, None, :]
    Y = filtrer(X)[0, 0, 200:-200]  
    np.testing.assert_allclose(Y, sinus10[200:-200], atol=0.1)


@pytest.mark.skipif(not (NICU_DIR / "eeg1.edf").exists(), reason="eeg1.edf absent")
def test_bebe_1():
    r = pretraiter_bebe(1)
    assert r["X"].shape == (1748, 18, 1024)
    assert r["y"].shape == (1748,)
    assert r["y"][93] == 1    
    assert r["y"][675] == 0  
    assert r["plates"][500]   


def test_nom_electrode_accepte_ref_et_Ref():
    # Baby 1 writes "EEG Fp1-REF" but baby 4 writes "EEG Fp1-Ref"
    assert nom_electrode("EEG Fp1-REF") == "Fp1"
    assert nom_electrode("EEG Fp1-Ref") == "Fp1"
