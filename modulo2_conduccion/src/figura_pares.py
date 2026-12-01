"""Figura de calibración m2_pares_duplicados.png: pares a distintos niveles de similitud, marcando el umbral elegido."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_config, parser, ruta
from duplicados import pares_embedding, pares_phash, vecinos_embedding


def figura_pares(cfg, df, cand_phash, cand_emb, ruta_fig, um_h, um_e):
    fg = cfg["duplicados"]["figura"]
    rng = np.random.default_rng(fg["semilla"])
    base = ruta(cfg, "procesado")
    n = fg["n_pares"] // 2

    def elegir(cand, objetivos):
        sel = []
        arr = np.array([c[2] for c in cand])
        for o in objetivos:
            k = np.argsort(np.abs(arr - o))[:20]       # los 20 más cercanos al nivel objetivo, uno al azar
            sel.append(cand[int(rng.choice(k))]) if len(k) else None
        return sel

    obj_h = np.linspace(0, fg["max_hamming"], n).round()
    obj_e = np.linspace(0.995, 0.80, n)
    sel = [("pHash", t, um_h) for t in elegir(cand_phash, obj_h)] + [("coseno", t, um_e) for t in elegir(cand_emb, obj_e)]
    cols = 4
    filas = int(np.ceil(len(sel) / cols))
    fig, ejes = plt.subplots(filas, cols, figsize=(4.2 * cols, 2.5 * filas))
    for ax in np.ravel(ejes):
        ax.axis("off")
    for ax, (nom, (a, b, v, esp), um) in zip(np.ravel(ejes), sel):
        ims = [Image.open(base / df.loc[k, "ruta_procesada"]).convert("RGB") for k in (a, b)]
        ims = [im.resize((int(im.width * 200 / im.height), 200)) for im in ims]
        canvas = Image.new("RGB", (ims[0].width + ims[1].width + 4, 200), "white")
        canvas.paste(ims[0], (0, 0))
        canvas.paste(ims[1], (ims[0].width + 4, 0))
        ax.imshow(canvas)
        marca = (v <= um) if nom == "pHash" else (v >= um)
        txt = f"pHash={int(v)}" + (" (espejo)" if esp else "") if nom == "pHash" else f"coseno={v:.3f}"
        ax.set_title(f"{txt}  {'DUPLICADO' if marca else 'distinto'}", fontsize=9, color="crimson" if marca else "black")
    fig.suptitle(f"Pares a distintos niveles de similitud (umbral elegido: pHash <= {um_h}, coseno >= {um_e})", fontsize=12)
    fig.tight_layout()
    fig.savefig(ruta_fig, dpi=cfg["descripcion"]["dpi"])
    plt.close(fig)




def main():
    args = parser(__doc__).parse_args()
    cfg = cargar_config(args.config)
    dp = cfg["duplicados"]
    elegido = json.loads(ruta(cfg, "umbral_elegido").read_text(encoding="utf-8"))
    um_h, um_e = elegido["phash"], elegido["coseno"]
    df = pd.read_csv(ruta(cfg, "inventario"))
    ph, E = np.load(ruta(cfg, "phash")), np.load(ruta(cfg, "embeddings"))
    senal, extra, _ = pares_phash(ph[:, 0], ph[:, 1], um_h, dp["figura"]["max_hamming"], 300)
    if len(senal) > 3000:
        senal = [senal[i] for i in np.random.default_rng(dp["figura"]["semilla"]).choice(len(senal), 3000, replace=False)]
    idx, sim = vecinos_embedding(E, dp["embedding"]["vecinos_k"])
    _, cand_e = pares_embedding(idx, sim, um_e)
    f = ruta(cfg, "figuras") / "m2_pares_duplicados.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    figura_pares(cfg, df, senal + extra, cand_e, f, um_h, um_e)
    print(f"[figura_pares] {f} (umbral elegido: pHash <= {um_h}, coseno >= {um_e})")


if __name__ == "__main__":
    main()
