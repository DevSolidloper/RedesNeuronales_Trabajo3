"""Métricas de similitud entre particiones (pHash con espejo y embeddings), usadas por particion.py y verificar_fuga.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from duplicados import hamming_bloque


def analizar(part, ph, E, hams=(), coss=(), bloque=256):
    """part: array de nombres de partición por imagen.

    Devuelve, por imagen, la mejor similitud contra entrenamiento (h_tr, c_tr) y contra su propia partición
    (h_mis, c_mis; excluyéndose a sí misma), el Hamming mínimo y el coseno máximo entre imágenes de particiones
    distintas, y el número de pares no ordenados (i<j) de particiones distintas bajo cada umbral de `hams`
    (Hamming <= t) y de `coss` (coseno >= u).
    """
    n = len(part)
    es_tr = part == "entrenamiento"
    h, hf = ph[:, 0], ph[:, 1]
    h_tr = np.full(n, 99, dtype=np.int16)
    h_mis = np.full(n, 99, dtype=np.int16)
    c_tr = np.full(n, -2.0, dtype=np.float32)
    c_mis = np.full(n, -2.0, dtype=np.float32)
    h_min, c_max = 99, -2.0
    cruz_h = {t: 0 for t in hams}
    cruz_c = {u: 0 for u in coss}
    cols = np.arange(n)[None, :]
    for i0 in range(0, n, bloque):
        i1 = min(i0 + bloque, n)
        filas = np.arange(i0, i1)[:, None]
        propia = filas == cols
        misma = part[i0:i1, None] == part[None, :]
        D, _ = hamming_bloque(h, hf, i0, i1)
        S = E[i0:i1] @ E.T
        D = np.where(propia, 99, D)
        S = np.where(propia, -2.0, S)
        h_tr[i0:i1] = np.where(es_tr[None, :], D, 99).min(1)
        h_mis[i0:i1] = np.where(misma, D, 99).min(1)
        c_tr[i0:i1] = np.where(es_tr[None, :], S, -2.0).max(1)
        c_mis[i0:i1] = np.where(misma, S, -2.0).max(1)
        cruce = ~misma & (filas < cols)
        if cruce.any():
            h_min = min(h_min, int(D[cruce].min()))
            c_max = max(c_max, float(S[cruce].max()))
        for t in hams:
            cruz_h[t] += int(((D <= t) & cruce).sum())
        for u in coss:
            cruz_c[u] += int(((S >= u) & cruce).sum())
    return dict(h_tr=h_tr, h_mis=h_mis, c_tr=c_tr, c_mis=c_mis, hamming_min_cruce=h_min, coseno_max_cruce=c_max,
                cruz_phash=cruz_h, cruz_coseno=cruz_c)
