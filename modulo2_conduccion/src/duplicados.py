"""Detección de imágenes iguales o casi iguales: sha256, pHash (con espejo), embeddings y ráfagas EXIF.

Genera m2_pares_similares.csv, añade grupo_id al inventario, guarda pHash y embeddings
(usados luego por verificar_fuga.py) y la figura m2_pares_duplicados.png para calibrar umbrales.
"""
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import barra, cargar_config, parser, ruta


# ----------------------------------------------------------------------------- pHash
def phash_imagen(im, lado_dct):
    """pHash de 64 bits: gris lado x lado -> DCT 2D -> bloque 8x8 de bajas frecuencias -> umbral en la mediana."""
    g = np.asarray(im.convert("L").resize((lado_dct, lado_dct), Image.LANCZOS), dtype=np.float64)
    bloque = fft.dctn(g, type=2, norm="ortho")[:8, :8]
    bits = (bloque > np.median(bloque)).ravel()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def calcular_phash(cfg, df):
    """Devuelve array (N, 2) uint64: pHash de la imagen y de su versión volteada horizontalmente."""
    base, lado = ruta(cfg, "procesado"), cfg["duplicados"]["phash"]["lado_dct"]
    out = np.zeros((len(df), 2), dtype=np.uint64)
    for i, p in enumerate(df["ruta_procesada"]):
        with Image.open(base / p) as im:
            im = im.convert("RGB")
            out[i, 0] = phash_imagen(im, lado)
            out[i, 1] = phash_imagen(im.transpose(Image.FLIP_LEFT_RIGHT), lado)
        if (i + 1) % 500 == 0 or i + 1 == len(df):
            barra(i + 1, len(df), "  pHash")
    return out


def hamming_bloque(h, hf, i0, i1):
    """Distancia de Hamming mínima (directa o contra el espejo) entre h[i0:i1] y todas las imágenes.
    Devuelve (D, es_espejo)."""
    a = h[i0:i1, None]
    d_dir = np.bitwise_count(a ^ h[None, :])
    d_esp = np.bitwise_count(a ^ hf[None, :])
    return np.minimum(d_dir, d_esp).astype(np.int16), d_esp < d_dir


# ----------------------------------------------------------------------------- Embeddings
def calcular_embeddings(cfg, df):
    import torch
    import torchvision
    from torchvision import transforms

    e = cfg["duplicados"]["embedding"]
    torch.hub.set_dir(str(ruta(cfg, "modelos_preentrenados")))   # caché de pesos ImageNet (no versionada)
    torch.set_num_threads(e["hilos_torch"])
    if e["modelo"] == "resnet18":
        red = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        red.fc = torch.nn.Identity()
    elif e["modelo"] == "mobilenet_v3_large":
        red = torchvision.models.mobilenet_v3_large(weights=torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        red.classifier = torch.nn.Identity()
    else:
        raise ValueError(f"modelo no soportado: {e['modelo']}")
    red.eval()
    for p in red.parameters():
        p.requires_grad_(False)
    tf = transforms.Compose([
        transforms.Resize((e["lado"], e["lado"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    base = ruta(cfg, "procesado")
    rutas = list(df["ruta_procesada"])
    feats = []
    with torch.no_grad():
        for i in range(0, len(rutas), e["tam_lote"]):
            lote = torch.stack([tf(Image.open(base / p).convert("RGB")) for p in rutas[i:i + e["tam_lote"]]])
            f = red(lote).flatten(1)
            feats.append(torch.nn.functional.normalize(f, dim=1).numpy().astype(np.float32))
            barra(min(i + e["tam_lote"], len(rutas)), len(rutas), "  embeddings")
    return np.concatenate(feats)


def vecinos_embedding(E, k, bloque=512):
    """Para cada imagen devuelve sus k vecinos más cercanos (coseno): índices y similitudes."""
    n = len(E)
    idx = np.zeros((n, k), dtype=np.int32)
    sim = np.zeros((n, k), dtype=np.float32)
    for i0 in range(0, n, bloque):
        S = E[i0:i0 + bloque] @ E.T
        S[np.arange(S.shape[0]), np.arange(i0, i0 + S.shape[0])] = -2.0   # excluir la propia imagen
        top = np.argpartition(-S, k, axis=1)[:, :k]
        s_top = np.take_along_axis(S, top, 1)
        orden = np.argsort(-s_top, axis=1)
        idx[i0:i0 + bloque] = np.take_along_axis(top, orden, 1)
        sim[i0:i0 + bloque] = np.take_along_axis(s_top, orden, 1)
    return idx, sim


# ----------------------------------------------------------------------------- Pares por señal
def pares_sha(df):
    filas = []
    for _, g in df.groupby("sha256"):
        ix = list(g.index)
        filas += [(ix[0], j, 0.0, False) for j in ix[1:]]   # estrella respecto al primero (misma componente)
    return filas


def pares_phash(h, hf, umbral, max_fig, tope_fig):
    """Pares con Hamming <= umbral (señal) y muestras con distancia en (umbral, max_fig] para la figura."""
    n = len(h)
    senal, extra = [], []
    contador = np.zeros(65, dtype=np.int64)
    por_dist = {}
    for i0 in range(0, n, 256):
        D, esp = hamming_bloque(h, hf, i0, i0 + 256)
        filas = np.arange(D.shape[0])[:, None] + i0
        D = np.where(np.arange(n)[None, :] > filas, D, 99)    # solo j > i
        contador += np.bincount(D[D < 65].ravel(), minlength=65)
        ii, jj = np.nonzero(D <= max_fig)
        for a, b in zip(ii, jj):
            d = int(D[a, b])
            t = (i0 + int(a), int(b), float(d), bool(esp[a, b]))
            if d <= umbral:
                senal.append(t)
            elif len(por_dist.setdefault(d, [])) < tope_fig:
                por_dist[d].append(t)
        barra(min(i0 + 256, n), n, "  pares pHash")
    for v in por_dist.values():
        extra += v
    return senal, extra, contador


def pares_embedding(idx, sim, umbral):
    vistos, todos = set(), []
    for i in range(len(idx)):
        for j, s in zip(idx[i], sim[i]):
            a, b = (i, int(j)) if i < j else (int(j), i)
            if (a, b) in vistos:
                continue
            vistos.add((a, b))
            todos.append((a, b, float(s), False))
    return [t for t in todos if t[2] >= umbral], todos


def pares_embedding_exacto(E, umbral, bloque=512):
    """Todos los pares i<j con similitud coseno >= umbral (comparación exhaustiva por bloques)."""
    n, filas = len(E), []
    for i0 in range(0, n, bloque):
        S = E[i0:i0 + bloque] @ E.T
        S[np.arange(S.shape[0])[:, None] + i0 >= np.arange(n)[None, :]] = -2.0   # solo j > i
        a, b = np.nonzero(S >= umbral)
        filas += [(i0 + int(x), int(y), float(S[x, y]), False) for x, y in zip(a, b)]
    return filas


def pares_exif(df, segundos):
    d = df[["exif_make", "exif_model", "exif_fecha_original"]].copy()
    d["t"] = pd.to_datetime(d["exif_fecha_original"], format="%Y:%m:%d %H:%M:%S", errors="coerce")
    d = d.dropna(subset=["t", "exif_model"])
    filas = []
    for _, g in d.groupby([d["exif_make"].fillna(""), "exif_model"]):
        g = g.sort_values("t")
        ix, ts = g.index.to_numpy(), g["t"].astype("int64").to_numpy() / 1e9
        for a in range(len(ix)):
            b = a + 1
            while b < len(ix) and ts[b] - ts[a] <= segundos:
                filas.append((int(ix[a]), int(ix[b]), float(ts[b] - ts[a]), False))
                b += 1
    return filas


# ----------------------------------------------------------------------------- Grafo y figura
def componentes(n, pares):
    if not pares:
        return np.arange(n)
    a = [p[0] for p in pares]
    b = [p[1] for p in pares]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]




def cargar_o_calcular(cfg, df):
    """pHash y embeddings: se reutilizan si existen y coinciden en tamaño (salvo duplicados.recalcular)."""
    dp = cfg["duplicados"]
    p_ph, p_em = ruta(cfg, "phash", crear=True), ruta(cfg, "embeddings", crear=True)
    ph = E = None
    if not dp["recalcular"] and p_ph.exists():
        ph = np.load(p_ph)
        if len(ph) != len(df):
            ph = None
    if ph is None:
        print("[duplicados] pHash")
        ph = calcular_phash(cfg, df)
        np.save(p_ph, ph)
    if not dp["recalcular"] and p_em.exists():
        E = np.load(p_em)
        if len(E) != len(df):
            E = None
    if E is None:
        print("[duplicados] embeddings")
        E = calcular_embeddings(cfg, df)
        np.save(p_em, E)
    return ph, E


def main():
    args = parser(__doc__).parse_args()
    cfg = cargar_config(args.config)
    dp = cfg["duplicados"]
    df = pd.read_csv(ruta(cfg, "inventario"))
    t0 = time.time()
    ph, E = cargar_o_calcular(cfg, df)
    todos = [(a, b, "sha256", v, esp) for a, b, v, esp in pares_sha(df)]
    p_h, _, hist = pares_phash(ph[:, 0], ph[:, 1], dp["phash"]["umbral_exploracion"], dp["phash"]["umbral_exploracion"], 0)
    todos += [(a, b, "phash", v, esp) for a, b, v, esp in p_h]
    p_e = pares_embedding_exacto(E, dp["embedding"]["umbral_exploracion"])
    todos += [(a, b, "embedding", v, esp) for a, b, v, esp in p_e]
    if dp["exif"]["activo"]:
        todos += [(a, b, "exif", v, esp) for a, b, v, esp in pares_exif(df, dp["exif"]["segundos_max"])]
    pares_df = pd.DataFrame(todos, columns=["a", "b", "senal", "valor", "espejo"])
    out = pd.DataFrame({"id_a": df.loc[pares_df["a"], "id"].to_numpy(), "id_b": df.loc[pares_df["b"], "id"].to_numpy(),
                        "senal": pares_df["senal"], "valor": pares_df["valor"].round(5), "espejo": pares_df["espejo"]})
    out.to_csv(ruta(cfg, "pares_similares", crear=True), index=False)
    print(f"[duplicados] pares candidatos (umbrales de exploración: pHash <= {dp['phash']['umbral_exploracion']}, "
          f"coseno >= {dp['embedding']['umbral_exploracion']}):")
    print(out["senal"].value_counts().reindex(["sha256", "phash", "embedding", "exif"], fill_value=0).to_string())
    print(f"[duplicados] {ruta(cfg, 'pares_similares')}; tiempo {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
