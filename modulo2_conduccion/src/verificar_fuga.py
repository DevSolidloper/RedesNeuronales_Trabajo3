"""Verifica que no haya fuga entre particiones: vecino más cercano (pHash con espejo y embedding) entre y dentro de particiones.

Compara además con una partición aleatoria por imagen (experimento para cuantificar la fuga de un split ingenuo).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_config, parser, ruta
from particion import particion_aleatoria
from similitud import analizar


def pares_csv_cruzados(cfg, ids, part):
    """Pares sha256 y EXIF (del CSV de duplicados) que cruzan particiones."""
    pares = pd.read_csv(ruta(cfg, "pares_similares"))
    mapa = dict(zip(ids, part))
    pares["cruza"] = pares["id_a"].map(mapa) != pares["id_b"].map(mapa)
    return {s: int(pares.loc[pares["senal"] == s, "cruza"].sum()) for s in ("sha256", "exif")}


def resumen(res, part, um_h, um_c):
    ev = part != "entrenamiento"
    return {
        "pares_cruzados_phash": res["cruz_phash"][um_h],
        "pares_cruzados_embedding": res["cruz_coseno"][um_c],
        "hamming_min_entre_particiones": res["hamming_min_cruce"],
        "coseno_max_entre_particiones": res["coseno_max_cruce"],
        "imagenes_val_prueba_con_vecino_entrenamiento_phash": int((res["h_tr"][ev] <= um_h).sum()),
        "imagenes_val_prueba_con_vecino_entrenamiento_embedding": int((res["c_tr"][ev] >= um_c).sum()),
        "n_val_prueba": int(ev.sum()),
        "hamming_min_a_entrenamiento": int(res["h_tr"][ev].min()),
        "coseno_max_a_entrenamiento": float(res["c_tr"][ev].max()),
    }


def main():
    args = parser(__doc__).parse_args()
    cfg = cargar_config(args.config)
    elegido = json.loads(ruta(cfg, "umbral_elegido").read_text(encoding="utf-8"))
    um_h, um_c = elegido["phash"], elegido["coseno"]
    inv = pd.read_csv(ruta(cfg, "inventario"))
    pt = pd.read_csv(ruta(cfg, "particion"))
    assert (pt["id"].to_numpy() == inv["id"].to_numpy()).all()
    ph, E = np.load(ruta(cfg, "phash")), np.load(ruta(cfg, "embeddings"))

    part = pt["particion"].to_numpy()
    r_grp = analizar(part, ph, E, [um_h], [um_c])
    s_grp = resumen(r_grp, part, um_h, um_c)
    s_grp.update({"pares_cruzados_" + k: v for k, v in pares_csv_cruzados(cfg, inv["id"], part).items()})

    pa = cfg["particion"]["aleatoria_por_imagen"]
    part_al = particion_aleatoria(inv, pa["proporciones"], pa["semilla"]).to_numpy()
    r_al = analizar(part_al, ph, E, [um_h], [um_c])
    s_al = resumen(r_al, part_al, um_h, um_c)
    s_al.update({"pares_cruzados_" + k: v for k, v in pares_csv_cruzados(cfg, inv["id"], part_al).items()})

    sal = {"umbral_hamming": um_h, "umbral_coseno": um_c, "particion_por_grupo": s_grp,
           "particion_aleatoria_por_imagen": s_al, "proporciones_aleatoria": pa["proporciones"]}
    carpeta = ruta(cfg, "resultados")
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "verificacion_fuga.json").write_text(json.dumps(sal, indent=2, ensure_ascii=False), encoding="utf-8")
    for nom, s in (("PARTICIÓN POR GRUPO", s_grp), ("PARTICIÓN ALEATORIA POR IMAGEN", s_al)):
        print(f"[fuga] {nom}")
        for k, v in s.items():
            print(f"    {k}: {v}")

    # Figura: vecino más cercano, misma partición vs entre particiones (val/prueba -> entrenamiento)
    ev = part != "entrenamiento"
    eva = part_al != "entrenamiento"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.arange(-0.5, 33.5, 1)
    ax[0].hist(np.minimum(r_grp["h_mis"][ev], 32), bins, alpha=0.6, label="misma partición (por grupo)", color="tab:blue")
    ax[0].hist(np.minimum(r_grp["h_tr"][ev], 32), bins, alpha=0.6, label="entre particiones: a entrenamiento (por grupo)", color="tab:green")
    ax[0].hist(np.minimum(r_al["h_tr"][eva], 32), bins, histtype="step", lw=2, label="a entrenamiento (split aleatorio)", color="tab:red")
    ax[0].axvline(um_h + 0.5, color="k", ls="--", label=f"umbral (Hamming <= {um_h})")
    ax[0].set(xlabel="Distancia de Hamming mínima del pHash (incluye espejo)", ylabel="Imágenes de validación/prueba",
              title="Vecino más cercano según pHash")
    bc = np.linspace(0.3, 1.0, 71)
    ax[1].hist(r_grp["c_mis"][ev], bc, alpha=0.6, label="misma partición (por grupo)", color="tab:blue")
    ax[1].hist(r_grp["c_tr"][ev], bc, alpha=0.6, label="entre particiones: a entrenamiento (por grupo)", color="tab:green")
    ax[1].hist(r_al["c_tr"][eva], bc, histtype="step", lw=2, label="a entrenamiento (split aleatorio)", color="tab:red")
    ax[1].axvline(um_c, color="k", ls="--", label=f"umbral (coseno >= {um_c})")
    ax[1].set(xlabel="Similitud coseno máxima de embeddings", title="Vecino más cercano según embedding")
    for a in ax:
        a.legend(fontsize=7)
    fig.tight_layout()
    f = ruta(cfg, "figuras") / "m2_verificacion_fuga.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f, dpi=cfg["descripcion"]["dpi"])
    plt.close(fig)

    fuga = (s_grp["pares_cruzados_phash"] + s_grp["pares_cruzados_embedding"]
            + s_grp["pares_cruzados_sha256"] + s_grp["pares_cruzados_exif"])
    print(f"[fuga] figura {f}")
    if fuga != 0:
        raise SystemExit(f"FALLA: hay {fuga} pares cruzando particiones en la partición por grupo")
    print("[fuga] OK: 0 pares sobre umbral entre particiones en la partición por grupo")


if __name__ == "__main__":
    main()
