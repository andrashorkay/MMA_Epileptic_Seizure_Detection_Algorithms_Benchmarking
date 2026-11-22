"""Tests du modèle DBConformer.

Le test principal compare notre modèle au code officiel : mêmes poids -> mêmes sorties.
Il demande une copie du dépôt officiel dans DBConformer/external/DBConformer_officiel :
    git clone https://github.com/wzwvv/DBConformer external/DBConformer_officiel
(sinon il est sauté).

Lancer depuis DBConformer/ : python3 -m pytest tests -v
"""
import importlib.util
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from src.model import DBConformer, compter_parametres

OFFICIEL = Path(__file__).resolve().parents[1] / "external/DBConformer_officiel/models/DBConformer.py"


def charger_modele_officiel():
    """Importe leur fichier sans installer timm : on fournit juste trunc_normal_."""
    if "timm.models.layers" not in sys.modules:
        layers = types.ModuleType("timm.models.layers")
        layers.trunc_normal_ = torch.nn.init.trunc_normal_
        sys.modules["timm"] = types.ModuleType("timm")
        sys.modules["timm.models"] = types.ModuleType("timm.models")
        sys.modules["timm.models.layers"] = layers
    spec = importlib.util.spec_from_file_location("dbconformer_officiel", OFFICIEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DBConformer


def copier_poids(source, cible):
    """Copie les poids de `source` dans `cible`, dans l'ordre (les noms diffèrent)."""
    s, c = source.state_dict(), cible.state_dict()
    assert len(s) == len(c), "pas le même nombre de tenseurs"
    nouveau = {}
    for (nom_s, val_s), (nom_c, val_c) in zip(s.items(), c.items()):
        assert val_s.shape == val_c.shape, f"{nom_s} {tuple(val_s.shape)} != {nom_c} {tuple(val_c.shape)}"
        nouveau[nom_c] = val_s.clone()
    cible.load_state_dict(nouveau)


def test_forme_de_sortie():
    m = DBConformer().eval()
    sortie = m(torch.randn(5, 18, 1024))
    assert sortie.shape == (5, 2)
    poids = m.dernieres_attentions_voies
    assert poids.shape == (5, 18)
    torch.testing.assert_close(poids.sum(dim=1), torch.ones(5))  # les poids somment à 1


def test_apprend_quelque_chose():
    """Sur un petit lot fixe, quelques pas d'entraînement doivent faire baisser la perte."""
    torch.manual_seed(0)
    m = DBConformer()
    x, y = torch.randn(32, 18, 1024), torch.randint(0, 2, (32,))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    pertes = []
    for _ in range(30):
        perte = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad()
        perte.backward()
        opt.step()
        pertes.append(perte.item())
    assert pertes[-1] < pertes[0]


@pytest.mark.skipif(not OFFICIEL.exists(), reason="dépôt officiel absent")
@pytest.mark.parametrize("n_echantillons, patch, data_name", [
    (1024, 128, "MI1-7"),       # NICU : leur code ne coupe rien si data_name == 'MI1-7'
    (1001, 125, "BNCI2014001"),  # MI : leur code coupe 1 point -> 1000
])
def test_identique_au_code_officiel(n_echantillons, patch, data_name):
    Officiel = charger_modele_officiel()
    args = Namespace(data_name=data_name, chn=18, patch_size=patch, time_sample_num=n_echantillons,
                     class_num=2, spa_dim=16, gate_flag=False, posemb_flag=True, branch="all",
                     chn_atten_flag=True)
    torch.manual_seed(0)
    leur = Officiel(args, emb_size=60, tem_depth=2, chn_depth=2, chn=18, n_classes=2).eval()
    notre = DBConformer(n_voies=18, n_echantillons=n_echantillons, patch_size=patch, emb=60).eval()

    assert compter_parametres(leur) == compter_parametres(notre)
    copier_poids(leur, notre)

    x = torch.randn(4, 18, n_echantillons)
    _, sortie_leur = leur(x.unsqueeze(1))  # leur modèle attend (B, 1, C, T)
    torch.testing.assert_close(notre(x), sortie_leur)
