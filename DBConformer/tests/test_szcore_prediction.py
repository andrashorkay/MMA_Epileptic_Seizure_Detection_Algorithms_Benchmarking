# Tests for the probabilities computed from the model, with a small untrained model and crafted signals
# Run from DBConformer/ : python3 -m pytest tests/test_szcore_prediction.py -v

import numpy as np
import pandas as pd
import torch

from src.entrainement_loso import predire
from src.model import DBConformer
from src.szcore_lecture import pretraiter_raw
from src.szcore_prediction import lire_crises_tsv, predire_raw, predire_windows
from tests.test_szcore_lecture import NOMS_SZCORE, faux_raw, faux_signal


def modele_neuf():
    torch.manual_seed(0)
    return DBConformer(n_voies=18, n_echantillons=1024).eval()


def test_une_proba_par_fenetre():
    raw = faux_raw(faux_signal(30), [n + "-Avg" for n in NOMS_SZCORE])
    res = predire_raw(modele_neuf(), raw)
    assert res["probas"].shape == (7,)
    assert list(res["debuts"]) == [0, 4, 8, 12, 16, 20, 24]
    assert np.all((res["probas"] >= 0) & (res["probas"] <= 1))


def test_meme_proba_que_pendant_l_entrainement():
    raw = faux_raw(faux_signal(30), [n + "-Avg" for n in NOMS_SZCORE])
    modele = modele_neuf()
    X = torch.from_numpy(pretraiter_raw(raw)["X"])
    np.testing.assert_allclose(predire_raw(modele, raw)["probas"], predire(modele, X, "cpu"), atol=1e-6)


def test_lire_crises_tsv(tmp_path):
    edf = tmp_path / "sub-00_run-00_eeg.edf"
    assert lire_crises_tsv(edf) == []  # no tsv -> no seizure
    pd.DataFrame({"onset": [10.0, 50.0], "duration": [5.0, 3.0],
                  "eventType": ["sz_foc", "bckg"]}).to_csv(
        tmp_path / "sub-00_run-00_events.tsv", sep="\t", index=False)
    assert lire_crises_tsv(edf) == [(10.0, 15.0)]  # only "sz..." lines are seizures


def test_aucune_fenetre():
    r = {"X": np.zeros((0, 18, 1024), dtype=np.float32), "debuts": np.arange(0),
         "plates": np.zeros(0, dtype=bool), "secondes_signal": 2.0}
    assert len(predire_windows(None, r)["probas"]) == 0
