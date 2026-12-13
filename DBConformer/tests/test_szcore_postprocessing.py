# Test for the seizure interval construction from the 4s windows probabilities. 
# Run from DBConformer/ : python3 -m pytest tests/test_szcore_postprocessing.py -v


from datetime import datetime

import numpy as np
import pandas as pd

from src.szcore_postprocessing import (
    COLONNES, Reglages, ecrire_tsv, fusionner, lisser, nettoyer, probas_vers_intervalles)


DEBUTS = np.arange(12) * 4
P = np.array([.01, .02, .62, .03, .05, .85, .97, .40, .99, .95, .10, .02])


def test_lissage_de_l_exemple():
    attendu = [.015, .217, .223, .233, .31, .623, .74, .787, .78, .68, .357, .06]
    np.testing.assert_allclose(lisser(P, 3), attendu, atol=1e-3)


def test_exemple_avec_lissage_une_seule_crise():
    assert probas_vers_intervalles(DEBUTS, P) == [(20.0, 40.0)]


def test_exemple_sans_lissage_trois_intervalles():
    sans = Reglages(largeur=1, duree_min=0)
    assert probas_vers_intervalles(DEBUTS, P, sans) == [(8.0, 12.0), (20.0, 28.0), (32.0, 40.0)]


def test_crise_jusqu_a_la_fin():
    # The last interval must be closed even if the recording ends during the seizure
    assert fusionner(np.array([0, 0, 1, 1], bool), np.arange(4) * 4) == [(8.0, 16.0)]


def test_nettoyer():
    intervalles = [(0.0, 4.0), (8.0, 20.0), (40.0, 44.0)]
    assert nettoyer(intervalles) == intervalles  # default = off
    assert nettoyer(intervalles, trou_max=4) == [(0.0, 20.0), (40.0, 44.0)]
    assert nettoyer(intervalles, duree_min=10) == [(8.0, 20.0)]


def test_tsv_avec_crises(tmp_path):
    f = tmp_path / "sub-00_events.tsv"
    ecrire_tsv([(20.0, 40.0)], f, 48.0, datetime(2016, 1, 1, 20, 51, 43))
    lignes = f.read_text().splitlines()
    assert lignes[0].split("\t") == COLONNES
    assert lignes[1] == "20.00\t20.00\tsz\tn/a\tn/a\t2016-01-01 20:51:43\t48.00"


def test_tsv_sans_crise(tmp_path):
    f = tmp_path / "sub-00_events.tsv"
    ecrire_tsv([], f, 2102.0)
    t = pd.read_csv(f, sep="\t")
    assert len(t) == 1
    assert (t.loc[0, "onset"], t.loc[0, "duration"], t.loc[0, "eventType"]) == (0, 2102, "bckg")


def test_enregistrement_tres_court():
    for n in (0, 1, 2):
        assert len(lisser(np.ones(n), 3)) == n
        assert probas_vers_intervalles(np.arange(n) * 4, np.ones(n)) == []
