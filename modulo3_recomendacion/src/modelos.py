"""Modelos de referencia y Recomendador Neuronal Híbrido para el Módulo 3."""
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


class ModeloPopularidad:
    """Referencia no personalizada basada en conteo de interacciones y popularidad de catálogo."""

    def __init__(self, peso_conteo=0.7, peso_catalogo=0.3):
        self.peso_conteo = float(peso_conteo)
        self.peso_catalogo = float(peso_catalogo)
        self.scores_items = None
        self._n_usuarios = 0

    def ajustar(self, train_df, n_usuarios, n_items, pop_catalogo=None):
        self._n_usuarios = int(n_usuarios)
        conteos = np.zeros(n_items, dtype=np.float32)
        for row in train_df.itertuples(index=False):
            conteos[int(row.dest_idx)] += 1.0

        pop_inter = conteos / max(1.0, float(conteos.max()))
        if pop_catalogo is not None:
            cat = np.asarray(pop_catalogo, dtype=np.float32)
            cat_max = float(cat.max()) if len(cat) > 0 else 1.0
            pop_cat = cat / max(1e-8, cat_max)
            self.scores_items = self.peso_conteo * pop_inter + self.peso_catalogo * pop_cat
        else:
            self.scores_items = pop_inter
        return self

    def predecir_matriz(self, n_usuarios=None):
        n_u = int(n_usuarios) if n_usuarios is not None else self._n_usuarios
        return np.tile(self.scores_items[None, :], (n_u, 1))

class ModeloColaborativoSVD:
    """Referencia de filtrado colaborativo matricial mediante SVD truncada."""

    def __init__(self, n_componentes=16):
        self.n_componentes = int(n_componentes)
        self.predicciones = None

    def ajustar(self, train_df, n_usuarios, n_items):
        filas = train_df["user_idx"].to_numpy(dtype=np.int32)
        cols = train_df["dest_idx"].to_numpy(dtype=np.int32)
        vals = train_df["Rating"].to_numpy(dtype=np.float32)

        mat = csr_matrix((vals, (filas, cols)), shape=(n_usuarios, n_items)).toarray()
        mascara = mat > 0
        conteos = mascara.sum(axis=1)
        media_global = float(vals.mean()) if len(vals) > 0 else 3.0
        medias_u = np.where(conteos > 0, mat.sum(axis=1) / np.maximum(1, conteos), media_global)
        mat_centrada = np.where(mascara, mat - medias_u[:, None], 0.0)

        k = max(1, min(self.n_componentes, min(n_usuarios, n_items) - 1))
        u, s, vt = svds(mat_centrada, k=k, random_state=42)
        orden = np.argsort(-s)
        u, s, vt = u[:, orden], s[orden], vt[orden, :]
        self.predicciones = (u @ np.diag(s) @ vt) + medias_u[:, None]
        return self

    def predecir_matriz(self):
        return self.predicciones


class RecomendadorNeuronalHibrido(nn.Module):
    """Arquitectura neuronal híbrida de dos torres con interacción bilineal y MLP."""

    def __init__(
        self,
        n_usuarios,
        n_items,
        dim_user_feat,
        dim_dest_feat,
        dim_embedding=24,
        capas_ocultas=(64, 32),
        dropout=0.2,
        usar_contenido_usuario=True,
        usar_contenido_destino=True,
    ):
        super().__init__()
        self.usar_contenido_usuario = usar_contenido_usuario
        self.usar_contenido_destino = usar_contenido_destino

        self.emb_usuario = nn.Embedding(n_usuarios, dim_embedding)
        self.emb_destino = nn.Embedding(n_items, dim_embedding)

        if usar_contenido_usuario:
            self.proj_user = nn.Sequential(
                nn.Linear(dim_user_feat, dim_embedding),
                nn.ReLU(),
            )
        if usar_contenido_destino:
            self.proj_dest = nn.Sequential(
                nn.Linear(dim_dest_feat, dim_embedding),
                nn.ReLU(),
            )

        self.fusion_user = nn.Sequential(
            nn.Linear(dim_embedding * (2 if usar_contenido_usuario else 1), dim_embedding),
            nn.LayerNorm(dim_embedding),
            nn.ReLU(),
        )
        self.fusion_dest = nn.Sequential(
            nn.Linear(dim_embedding * (2 if usar_contenido_destino else 1), dim_embedding),
            nn.LayerNorm(dim_embedding),
            nn.ReLU(),
        )

        bloques = []
        in_dim = dim_embedding * 3
        for h in capas_ocultas:
            bloques.extend([
                nn.Linear(in_dim, int(h)),
                nn.LayerNorm(int(h)),
                nn.ReLU(),
                nn.Dropout(float(dropout)),
            ])
            in_dim = int(h)
        bloques.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*bloques)

        self._inicializar_pesos()

    def _inicializar_pesos(self):
        nn.init.normal_(self.emb_usuario.weight, std=0.05)
        nn.init.normal_(self.emb_destino.weight, std=0.05)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def representar_usuario(self, user_ids, user_feats, solo_contenido=False):
        if solo_contenido and self.usar_contenido_usuario:
            u_emb = torch.zeros(
                (user_feats.size(0), self.emb_usuario.embedding_dim),
                device=user_feats.device,
                dtype=user_feats.dtype,
            )
        else:
            u_emb = self.emb_usuario(user_ids)

        if self.usar_contenido_usuario:
            u_cnt = self.proj_user(user_feats)
            h_u = self.fusion_user(torch.cat([u_emb, u_cnt], dim=-1))
        else:
            h_u = self.fusion_user(u_emb)
        return h_u

    def representar_destino(self, dest_ids, dest_feats):
        d_emb = self.emb_destino(dest_ids)
        if self.usar_contenido_destino:
            d_cnt = self.proj_dest(dest_feats)
            h_d = self.fusion_dest(torch.cat([d_emb, d_cnt], dim=-1))
        else:
            h_d = self.fusion_dest(d_emb)
        return h_d

    def forward(self, user_ids, dest_ids, user_feats, dest_feats, solo_contenido_usuario=False):
        h_u = self.representar_usuario(user_ids, user_feats, solo_contenido=solo_contenido_usuario)
        h_d = self.representar_destino(dest_ids, dest_feats)
        interaccion = torch.cat([h_u, h_d, h_u * h_d], dim=-1)
        return self.mlp(interaccion).squeeze(-1)

    @torch.no_grad()
    def predecir_matriz_completa(self, X_user, X_dest, solo_contenido_usuario=False):
        self.eval()
        device = next(self.parameters()).device
        n_u = X_user.size(0)
        n_d = X_dest.size(0)
        u_ids = torch.arange(n_u, device=device)
        d_ids = torch.arange(n_d, device=device)

        h_u = self.representar_usuario(u_ids, X_user.to(device), solo_contenido=solo_contenido_usuario)
        h_d = self.representar_destino(d_ids, X_dest.to(device))

        scores = np.zeros((n_u, n_d), dtype=np.float32)
        for i in range(n_u):
            hu_rep = h_u[i].unsqueeze(0).expand(n_d, -1)
            inter = torch.cat([hu_rep, h_d, hu_rep * h_d], dim=-1)
            logits = self.mlp(inter).squeeze(-1)
            scores[i] = torch.sigmoid(logits).cpu().numpy()
        return scores