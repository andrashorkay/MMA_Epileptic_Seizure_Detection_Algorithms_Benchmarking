"""Modèle DBConformer (Wang et al., IEEE JBHI 2026), réimplémenté.

Fidèle au code officiel `models/DBConformer.py` (github.com/wzwvv/DBConformer, commit 02cf632),
dans la configuration utilisée par les auteurs (deux branches, attention sur les voies,
encodage de position, pas de « gate »). Le test `tests/test_model.py` vérifie qu'on obtient
exactement les mêmes sorties que leur code, à poids égaux.

Différences volontaires avec le code officiel :
  1. Bug corrigé : leur Stem retire toujours le dernier échantillon (prévu pour des fenêtres
     de 1001 points). Avec nos fenêtres de 1024 points, ça donnerait 7 patchs au lieu de 8 et
     un plantage. Ici on coupe le signal à P x patch_size points : 1001 -> 1000, 1024 -> 1024.
  2. Entrée de forme (B, C, T) au lieu de (B, 1, C, T).
  3. Sortie : seulement les logits (B, 2). Les poids d'attention sur les voies sont gardés
     dans `self.dernieres_attentions_voies` pour des figures éventuelles.

Point à signaler dans le rapport : la Table S6 du supplément annonce 2 têtes d'attention,
mais leur code en utilise 10 (valeur par défaut jamais modifiée). On suit le code.

Vue d'ensemble, pour une fenêtre X de taille C x T (18 x 1024) :

    branche temporelle :  X -> 8 « patchs » de temps, chacun résumé par un vecteur de taille D
                            -> Transformer (les 8 patchs s'observent entre eux)
                            -> moyenne des 8 vecteurs                      -> x_t (taille D)
    branche spatiale   :  X -> 18 voies, chacune résumée par un vecteur de taille D
                            -> Transformer (les 18 voies s'observent entre elles)
                            -> moyenne pondérée (poids appris par voie)    -> x_s (taille D)
    classifieur        :  [x_t, x_s] (taille 2D) -> 3 couches linéaires -> 2 logits
"""
import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Branche temporelle : découpe en patchs
# ---------------------------------------------------------------------------
class EmbeddingTemporel(nn.Module):
    """(B, C, T) -> (B, P, D) : P patchs de temps, chacun décrit par D nombres.

    1. mélange des C voies en D « voies virtuelles » (convolution 1x1 = matrice D x C)
    2. filtre temporel de 63 points sur chaque voie virtuelle (convolution « depthwise »)
    3. GELU (non-linéarité), puis moyenne sur des blocs de `patch_size` points -> P patchs
    """

    def __init__(self, n_voies, emb, patch_size, n_patchs, noyau=63):
        super().__init__()
        self.longueur_utile = n_patchs * patch_size
        self.melange_voies = nn.Conv1d(n_voies, emb, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(emb)
        self.filtre_temporel = nn.Conv1d(emb, emb, kernel_size=noyau, groups=emb,
                                         padding=noyau // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(emb)
        self.moyenne_patch = nn.AvgPool1d(patch_size, patch_size)
        self.dropout = nn.Dropout(0.5)

        # Initialisation comme dans le code officiel (uniquement pour ce bloc).
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.trunc_normal_(m.weight, std=0.01)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out = self.bn1(self.melange_voies(x))
        out = self.bn2(self.filtre_temporel(out))
        out = F.gelu(out)
        out = out[:, :, : self.longueur_utile]  # correction du bug 1023/1024
        out = self.dropout(self.moyenne_patch(out))  # (B, D, P)
        return out.permute(0, 2, 1)  # (B, P, D)


# ---------------------------------------------------------------------------
# Branche spatiale : un vecteur par voie
# ---------------------------------------------------------------------------
class EmbeddingSpatial(nn.Module):
    """(B, C, T) -> (B, C, D) : chaque voie, prise seule, est résumée par D nombres.

    Le même petit réseau est appliqué à chacune des C voies : 16 filtres de 25 points
    (pas de 5), ELU, moyenne sur tout le temps, puis une couche linéaire 16 -> D.
    """

    def __init__(self, emb, spa_dim=16):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(1, spa_dim, kernel_size=25, stride=5, padding=12),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(spa_dim, emb),
        )

    def forward(self, x):
        B, C, T = x.shape
        out = self.encodeur(x.reshape(B * C, 1, T))  # chaque voie devient un « exemple »
        return out.view(B, C, -1)


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------
class AttentionMultiTetes(nn.Module):
    """Auto-attention : chaque jeton (patch ou voie) devient une moyenne pondérée des
    autres, avec des poids softmax(Q K^T / sqrt(D)).

    Comme dans le code officiel, on divise par sqrt(D) (taille totale) et non par
    sqrt(D / têtes) comme dans le Transformer standard.
    """

    def __init__(self, emb, n_tetes, dropout):
        super().__init__()
        self.emb, self.n_tetes = emb, n_tetes
        # Même ordre de déclaration que le code officiel (keys, queries, values).
        self.keys = nn.Linear(emb, emb)
        self.queries = nn.Linear(emb, emb)
        self.values = nn.Linear(emb, emb)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(emb, emb)

    def _tetes(self, x):  # (B, N, D) -> (B, têtes, N, D/têtes)
        B, N, _ = x.shape
        return x.view(B, N, self.n_tetes, -1).transpose(1, 2)

    def forward(self, x):
        q, k, v = self._tetes(self.queries(x)), self._tetes(self.keys(x)), self._tetes(self.values(x))
        poids = F.softmax(q @ k.transpose(-1, -2) / self.emb ** 0.5, dim=-1)
        out = self.dropout(poids) @ v  # (B, têtes, N, D/têtes)
        out = out.transpose(1, 2).reshape(x.shape)
        return self.projection(out)


class BlocTransformer(nn.Module):
    """x + Attention(LayerNorm(x)), puis x + MLP(LayerNorm(x))."""

    def __init__(self, emb, n_tetes=10, dropout=0.5, expansion=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb)
        self.attention = AttentionMultiTetes(emb, n_tetes, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(emb)
        self.mlp = nn.Sequential(
            nn.Linear(emb, expansion * emb), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(expansion * emb, emb),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop1(self.attention(self.norm1(x)))
        x = x + self.drop2(self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Modèle complet
# ---------------------------------------------------------------------------
class DBConformer(nn.Module):
    """Valeurs par défaut = configuration NICU (Table S6 + code officiel)."""

    def __init__(self, n_voies=18, n_echantillons=1024, n_classes=2, patch_size=128,
                 emb=60, profondeur_temporelle=2, profondeur_spatiale=2, n_tetes=10,
                 spa_dim=16):
        super().__init__()
        n_patchs = n_echantillons // patch_size  # 1024 // 128 = 8

        self.embedding_temporel = EmbeddingTemporel(n_voies, emb, patch_size, n_patchs)
        self.embedding_spatial = EmbeddingSpatial(emb, spa_dim)
        # Encodages de position : un vecteur appris par patch / par voie, ajouté à l'entrée,
        # pour que le Transformer sache « où » se trouve chaque jeton.
        self.position_temporelle = nn.Parameter(torch.randn(1, n_patchs, emb))
        self.position_spatiale = nn.Parameter(torch.randn(1, n_voies, emb))

        self.transformer_temporel = nn.Sequential(
            *[BlocTransformer(emb, n_tetes) for _ in range(profondeur_temporelle)])
        self.transformer_spatial = nn.Sequential(
            *[BlocTransformer(emb, n_tetes) for _ in range(profondeur_spatiale)])

        self.classifieur = nn.Sequential(
            nn.Linear(2 * emb, 64), nn.ELU(), nn.Dropout(0.5),
            nn.Linear(64, 32), nn.ELU(), nn.Dropout(0.3),
            nn.Linear(32, n_classes),
        )
        # Attention sur les voies : un score par voie -> softmax -> poids qui somment à 1.
        self.score_voie = nn.Sequential(nn.Linear(emb, emb), nn.Tanh(), nn.Linear(emb, 1))
        self.dernieres_attentions_voies = None

    def forward(self, x):  # x : (B, C, T)
        t = self.transformer_temporel(self.embedding_temporel(x) + self.position_temporelle)
        s = self.transformer_spatial(self.embedding_spatial(x) + self.position_spatiale)

        x_t = t.mean(dim=1)                                   # (B, D)
        poids = torch.softmax(self.score_voie(s), dim=1)      # (B, C, 1)
        x_s = (poids * s).sum(dim=1)                          # (B, D)
        self.dernieres_attentions_voies = poids.detach().squeeze(-1)

        return self.classifieur(torch.cat([x_t, x_s], dim=-1))  # (B, 2) logits


def compter_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = DBConformer()
    print("Paramètres (config NICU) :", compter_parametres(m))
    print("Sortie pour 4 fenêtres aléatoires :", tuple(m(torch.randn(4, 18, 1024)).shape))
