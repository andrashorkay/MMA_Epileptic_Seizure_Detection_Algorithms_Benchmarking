# tests for the SzCore reader on small crafted signals
# Run from DBConformer/ : python3 -m pytest tests/test_szcore_lecture.py -v

import mne
import numpy as np
import pytest

from src.nicu_preprocessing import decouper, filtrer, montage_bipolaire
from src.szcore_lecture import ELECTRODES, nom_electrode, pretraiter_raw

FS = 256

NOMS_SZCORE = ["Fp1", "F3", "C3", "P3", "O1", "F7", "T3", "T5", "Fz", "Cz",
               "Pz", "Fp2", "F4", "C4", "P4", "O2", "F8", "T4", "T6"]


def faux_raw(U_uv, noms, fs=FS):
    # Builds an mne recording 
    info = mne.create_info(list(noms), fs, ch_types="eeg")
    return mne.io.RawArray(U_uv * 1e-6, info, verbose="error")  # U is in µV, but mne keeps V


def faux_signal(secondes=30, graine=0):
    rng = np.random.default_rng(graine)
    return rng.normal(0, 20, size=(19, secondes * FS))  


def test_19_electrodes():
    assert len(ELECTRODES) == 19


def test_noms_acceptes():
    assert nom_electrode("Fp1-Avg") == "Fp1"
    assert nom_electrode("FP2-AVG") == "Fp2"
    assert nom_electrode("EEG T3-Avg") == "T3"
    assert nom_electrode("ECG") is None


def test_formes_et_debuts():
    r = pretraiter_raw(faux_raw(faux_signal(30), [n + "-Avg" for n in NOMS_SZCORE]))
    assert r["X"].shape == (7, 18, 1024)
    assert r["X"].dtype == np.float32
    assert list(r["debuts"]) == [0, 4, 8, 12, 16, 20, 24]


def test_meme_resultat_que_l_entrainement():
    # The szcore reader must give the same result as the NICU pipeline
    U = faux_signal(30)
    r = pretraiter_raw(faux_raw(U, [n + "-Avg" for n in NOMS_SZCORE]))
    attendu = filtrer(decouper(montage_bipolaire(U, NOMS_SZCORE), 7))
    np.testing.assert_allclose(r["X"], attendu, rtol=1e-4, atol=1e-3)


def test_la_reference_moyenne_s_annule():
    # adding the same signal to every electrode doesn't change anything after the bipolar montage
    U = faux_signal(20)
    commun = 100 * np.sin(2 * np.pi * 3 * np.arange(U.shape[1]) / FS)
    noms = [n + "-Avg" for n in NOMS_SZCORE]
    a = pretraiter_raw(faux_raw(U, noms))["X"]
    b = pretraiter_raw(faux_raw(U + commun, noms))["X"]
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_ordre_des_voies_et_voies_en_trop():
    # mixing the channels, adding a ECG chanel and capital letters do not change anything
    U = faux_signal(20)
    normal = pretraiter_raw(faux_raw(U, [n + "-Avg" for n in NOMS_SZCORE]))["X"]

    ordre = np.random.default_rng(1).permutation(19)
    U2 = np.vstack([U[ordre], np.zeros((1, U.shape[1]))])
    noms2 = [NOMS_SZCORE[i].upper() + "-AVG" for i in ordre] + ["ECG"]
    melange = pretraiter_raw(faux_raw(U2, noms2))["X"]
    np.testing.assert_allclose(normal, melange)


def test_electrode_manquante():
    with pytest.raises(ValueError, match="manquantes"):
        pretraiter_raw(faux_raw(faux_signal(10)[:18], [n + "-Avg" for n in NOMS_SZCORE[:18]]))


def test_mauvaise_frequence():
    with pytest.raises(ValueError, match="Fréquence"):
        pretraiter_raw(faux_raw(faux_signal(10), [n + "-Avg" for n in NOMS_SZCORE], fs=200))


NOMS_CHBMIT = ["FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FZ-CZ",
               "CZ-PZ", "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2"]
EN_ANCIENS_NOMS = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def bipolaire_chbmit(U):
    lignes = []
    for nom in NOMS_CHBMIT:
        a, b = (EN_ANCIENS_NOMS.get(x, x).capitalize() for x in nom.split("-"))
        lignes.append(U[NOMS_SZCORE.index(a)] - U[NOMS_SZCORE.index(b)])
    return np.array(lignes)


def test_nouveaux_noms_10_20():
    assert nom_electrode("T7") == "T3" and nom_electrode("P8") == "T6"


def test_bipolaire_chbmit_meme_resultat_que_19_electrodes():
    U = faux_signal(20)
    referentiel = pretraiter_raw(faux_raw(U, [n + "-Avg" for n in NOMS_SZCORE]))
    bipolaire = pretraiter_raw(faux_raw(bipolaire_chbmit(U), NOMS_CHBMIT))
    np.testing.assert_allclose(bipolaire["X"], referentiel["X"], atol=1e-3)
    assert bipolaire["secondes_signal"] == referentiel["secondes_signal"]


def test_bipolaire_ecrit_a_l_envers():
    U = faux_signal(20)
    B = bipolaire_chbmit(U)
    noms = list(NOMS_CHBMIT)
    i = noms.index("FP2-F4")
    noms[i], B[i] = "F4-FP2", -B[i]
    np.testing.assert_allclose(pretraiter_raw(faux_raw(B, noms))["X"],
                               pretraiter_raw(faux_raw(bipolaire_chbmit(U), NOMS_CHBMIT))["X"], atol=1e-3)


def test_bipolaire_incomplet():
    U = faux_signal(10)
    with pytest.raises(ValueError, match="manquantes"):
        pretraiter_raw(faux_raw(bipolaire_chbmit(U)[:17], NOMS_CHBMIT[:17]))
