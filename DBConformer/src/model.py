# DBConformer model, reimplemented according to the offical code : `models/DBConformer.py` (github.com/wzwvv/DBConformer, commit 02cf632)
# We have a few voluntary differences :
    # Their Stem always remove the last sample (it's made for windows of 1001 pts). With our 1024 windows, it would give 7 patches and not 8 -> it would fail
    # our input as shape (B, C, T) instead of (B, 1, C, T) 

# run from DBconformer/ : python3 -m src.model

import torch
from torch import nn
import torch.nn.functional as F


# Temporal branch

class EmbeddingTemporel(nn.Module):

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
        out = out[:, :, : self.longueur_utile]  # Bug correction
        out = self.dropout(self.moyenne_patch(out))  # (B, D, P)
        return out.permute(0, 2, 1)  # (B, P, D)



# Spatial branch

class EmbeddingSpatial(nn.Module):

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
        out = self.encodeur(x.reshape(B * C, 1, T))  
        return out.view(B, C, -1)



# Transformer

class AttentionMultiTetes(nn.Module):
    """Self-attention : chaque tocken devient une moyenne pondérée des
    autres, avec des poids softmax(Q K^T / sqrt(D)).

    Comme dans le code officiel, on divise par sqrt(D) (taille totale)
    """

    def __init__(self, emb, n_tetes, dropout):
        super().__init__()
        self.emb, self.n_tetes = emb, n_tetes
        self.keys = nn.Linear(emb, emb)
        self.queries = nn.Linear(emb, emb)
        self.values = nn.Linear(emb, emb)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(emb, emb)

    def _tetes(self, x):  
        B, N, _ = x.shape
        return x.view(B, N, self.n_tetes, -1).transpose(1, 2)

    def forward(self, x):
        q, k, v = self._tetes(self.queries(x)), self._tetes(self.keys(x)), self._tetes(self.values(x))
        poids = F.softmax(q @ k.transpose(-1, -2) / self.emb ** 0.5, dim=-1)
        out = self.dropout(poids) @ v  
        out = out.transpose(1, 2).reshape(x.shape)
        return self.projection(out)


class BlocTransformer(nn.Module):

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



# Complete model

class DBConformer(nn.Module):

    def __init__(self, n_voies=18, n_echantillons=1024, n_classes=2, patch_size=128,
                 emb=60, profondeur_temporelle=2, profondeur_spatiale=2, n_tetes=10,
                 spa_dim=16):
        super().__init__()
        n_patchs = n_echantillons // patch_size  # 1024 % 128 = 8

        self.embedding_temporel = EmbeddingTemporel(n_voies, emb, patch_size, n_patchs)
        self.embedding_spatial = EmbeddingSpatial(emb, spa_dim)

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
       
        self.score_voie = nn.Sequential(nn.Linear(emb, emb), nn.Tanh(), nn.Linear(emb, 1))
        self.dernieres_attentions_voies = None

    def forward(self, x):  # x : (B, C, T)
        t = self.transformer_temporel(self.embedding_temporel(x) + self.position_temporelle)
        s = self.transformer_spatial(self.embedding_spatial(x) + self.position_spatiale)

        x_t = t.mean(dim=1)                                   
        poids = torch.softmax(self.score_voie(s), dim=1)      
        x_s = (poids * s).sum(dim=1)                          
        self.dernieres_attentions_voies = poids.detach().squeeze(-1)

        return self.classifieur(torch.cat([x_t, x_s], dim=-1))  


def compter_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = DBConformer()
    print("Paramètres (config NICU) :", compter_parametres(m))
    print("Sortie pour 4 fenêtres aléatoires :", tuple(m(torch.randn(4, 18, 1024)).shape))
