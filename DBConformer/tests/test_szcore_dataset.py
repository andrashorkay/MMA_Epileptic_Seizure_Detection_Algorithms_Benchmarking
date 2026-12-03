# Tests for the whole-dataset script, on a tiny fake BIDS dataset (2 recordings of 20 s) and an untrained model
# Run from DBConformer/ : python3 -m pytest tests/test_szcore_dataset.py -v

import numpy as np
import pandas as pd
import pytest
import torch

from src.model import DBConformer
from src.szcore_dataset import chemin_sortie, traiter_dataset
from tests.test_szcore_lecture import NOMS_SZCORE, faux_signal

pyedflib = pytest.importorskip("pyedflib")  


def ecrire_faux_edf(chemin, U_uv, noms):
    from pyedflib import highlevel
    chemin.parent.mkdir(parents=True, exist_ok=True)
    entetes = highlevel.make_signal_headers(noms, dimension="uV", sample_frequency=256,
                                            physical_min=-1000, physical_max=1000)
    highlevel.write_edf(str(chemin), U_uv, entetes)


def faux_dataset(racine):
    noms = [n + "-Avg" for n in NOMS_SZCORE]
    for sujet in ["sub-00", "sub-01"]:
        ecrire_faux_edf(racine / sujet / "ses-01" / "eeg" / f"{sujet}_ses-01_task-szMonitoring_run-00_eeg.edf",
                        faux_signal(20), noms)


def modele_neuf():
    torch.manual_seed(0)
    return DBConformer(n_voies=18, n_echantillons=1024).eval()


def test_chemin_sortie(tmp_path):
    edf = tmp_path / "in" / "sub-00" / "ses-01" / "eeg" / "sub-00_run-00_eeg.edf"
    attendu = tmp_path / "out" / "sub-00" / "ses-01" / "eeg" / "sub-00_run-00_events.tsv"
    assert chemin_sortie(edf, tmp_path / "in", tmp_path / "out") == attendu


def test_un_tsv_par_enregistrement_meme_arborescence(tmp_path):
    faux_dataset(tmp_path / "in")
    r = traiter_dataset(modele_neuf(), tmp_path / "in", tmp_path / "out")
    assert len(r["faits"]) == 2 and not r["erreurs"]
    for sujet in ["sub-00", "sub-01"]:
        tsv = tmp_path / "out" / sujet / "ses-01" / "eeg" / f"{sujet}_ses-01_task-szMonitoring_run-00_events.tsv"
        t = pd.read_csv(tsv, sep="\t")
        assert np.allclose(t["recordingDuration"], 20.0)


def test_deja_fait_saute_sauf_refaire(tmp_path):
    faux_dataset(tmp_path / "in")
    traiter_dataset(modele_neuf(), tmp_path / "in", tmp_path / "out")
    r = traiter_dataset(modele_neuf(), tmp_path / "in", tmp_path / "out")
    assert len(r["sautes"]) == 2 and not r["faits"]
    r = traiter_dataset(modele_neuf(), tmp_path / "in", tmp_path / "out", refaire=True)
    assert len(r["faits"]) == 2


def test_un_fichier_casse_n_arrete_pas_les_autres(tmp_path):
    faux_dataset(tmp_path / "in")
    casse = tmp_path / "in" / "sub-02" / "ses-01" / "eeg" / "sub-02_ses-01_task-szMonitoring_run-00_eeg.edf"
    ecrire_faux_edf(casse, faux_signal(20)[:18], [n + "-Avg" for n in NOMS_SZCORE[:18]])  # 1 electrode missing
    r = traiter_dataset(modele_neuf(), tmp_path / "in", tmp_path / "out")
    assert len(r["faits"]) == 2
    assert list(r["erreurs"]) == [str(casse)]
