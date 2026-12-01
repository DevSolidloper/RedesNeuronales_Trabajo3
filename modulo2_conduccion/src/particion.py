"""Partición entrenamiento/validación/prueba por GRUPO (sin fuga), estratificada por clase con un algoritmo voraz.

Los grupos son componentes conexas de los pares similares (sha256, pHash con espejo, coseno de embeddings, ráfaga EXIF)
bajo una combinación de umbrales. Los grupos que superan `max_frac_grupo` del dataset van completos a entrenamiento; el
resto se reparte por grupos hasta 70/15/15 global. Se evalúan varias combinaciones de umbrales (config) y se elige la
primera factible, en el orden de la lista (de más a menos protectora: agrupa más pares).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_config, parser, ruta
from similitud import analizar


def grupos_para(inv_ids, pares, t_h, u_c):
    """Etiqueta de grupo por imagen: componentes conexas de los pares que cumplen los umbrales (sha256 y EXIF siempre)."""
    pos = {k: i for i, k in enumerate(inv_ids)}
    v, s = pares["valor"].to_numpy(), pares["senal"].to_numpy()
    ok = (s == "sha256") | (s == "exif") | ((s == "phash") & (v <= t_h)) | ((s == "embedding") & (v >= u_c))
    p = pares[ok]
    a, b = p["id_a"].map(pos).to_numpy(), p["id_b"].map(pos).to_numpy()
    n = len(inv_ids)
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def particionar_grupos(df, clases, proporciones, semilla, intentos, max_frac_grupo):
    """Devuelve (serie grupo->partición, error L1 relativo, número de grupos gigantes enviados a entrenamiento)."""
    nombres = list(proporciones)
    prop = np.array([proporciones[k] for k in nombres])
    tabla = pd.crosstab(df["grupo_id"], df["clase"]).reindex(columns=clases, fill_value=0)
    G = tabla.to_numpy(dtype=float)
    total = G.sum(0)
    objetivo = prop[:, None] * total[None, :]                 # (particiones, clases)
    gigante = G.sum(1) > max_frac_grupo * total.sum()
    rng = np.random.default_rng(semilla)
    mejor, mejor_err = None, np.inf
    for _ in range(intentos):
        # Orden: grupos grandes primero; el ruido aleatorio rompe empates y varía el recorrido entre intentos.
        orden = np.argsort(-(G.sum(1) + rng.random(len(G)) * 1.5))
        asig = np.zeros_like(objetivo)
        destino = np.zeros(len(G), dtype=int)
        asig[0] += G[gigante].sum(0)                          # los gigantes van a entrenamiento (índice 0)
        for g in orden:
            if gigante[g]:
                continue
            falta = (objetivo - asig) / np.maximum(objetivo, 1e-9)
            puntaje = (falta * G[g][None, :]).sum(1) + 1e-6 * rng.random(len(nombres))
            p = int(np.argmax(puntaje))
            destino[g] = p
            asig[p] += G[g]
        err = np.abs(asig - objetivo).sum() / total.sum()
        if err < mejor_err:
            mejor, mejor_err = destino.copy(), err
    return pd.Series([nombres[p] for p in mejor], index=tabla.index, name="particion"), mejor_err, int(gigante.sum())


def particion_aleatoria(df, proporciones, semilla):
    """Partición ingenua por imagen (experimento de fuga). Devuelve una serie con índice del df."""
    rng = np.random.default_rng(semilla)
    nombres = list(proporciones)
    n = len(df)
    perm = rng.permutation(n)
    cortes = np.cumsum([int(round(proporciones[k] * n)) for k in nombres])[:-1]
    etiquetas = np.empty(n, dtype=object)
    for nombre, ix in zip(nombres, np.split(perm, cortes)):
        etiquetas[ix] = nombre
    return pd.Series(etiquetas, index=df.index, name="particion")


def main():
    args = parser(__doc__).parse_args()
    cfg = cargar_config(args.config)
    pc = cfg["particion"]
    fz = pc["factibilidad"]
    clases = cfg["clases"]["orden"]
    nombres = list(pc["proporciones"])
    inv = pd.read_csv(ruta(cfg, "inventario"))
    pares = pd.read_csv(ruta(cfg, "pares_similares"))
    ph, E = np.load(ruta(cfg, "phash")), np.load(ruta(cfg, "embeddings"))
    n = len(inv)
    hams = sorted({c["phash"] for c in pc["candidatos"]})
    coss = sorted({c["coseno"] for c in pc["candidatos"]})
    total_clase = inv["clase"].value_counts().reindex(clases)

    filas, resultados = [], []
    for c in pc["candidatos"]:
        t_h, u_c = c["phash"], c["coseno"]
        d = inv[["id", "clase"]].copy()
        d["grupo_id"] = grupos_para(inv["id"], pares, t_h, u_c)
        por_grupo, err, n_gig = particionar_grupos(d, clases, pc["proporciones"], pc["semilla"], pc["intentos"], pc["max_frac_grupo"])
        d["particion"] = d["grupo_id"].map(por_grupo)
        tab = pd.crosstab(d["clase"], d["particion"]).reindex(index=clases, columns=nombres, fill_value=0)
        frac = tab.div(total_clase, axis=0)
        err_pp = float((frac - pd.Series(pc["proporciones"])).abs().to_numpy().max() * 100)
        tam = d.groupby("grupo_id").size()
        m = analizar(d["particion"].to_numpy(), ph, E, hams, coss)
        frac_glob = d["particion"].value_counts(normalize=True)
        crit = {
            "val_y_prueba_min_frac": bool(min(frac_glob["validacion"], frac_glob["prueba"]) >= fz["min_frac_val_prueba"]),
            "min_por_clase": bool(tab[["validacion", "prueba"]].to_numpy().min() >= fz["min_por_clase_val_prueba"]),
            "error_por_clase": bool(err_pp <= fz["max_error_clase_pp"]),
        }
        fila = {"phash": t_h, "coseno": u_c, "grupos": int(len(tam)), "mayor_grupo": int(tam.max()),
                "grupos_gigantes_a_entrenamiento": n_gig, "imagenes_en_gigantes": int(tam[tam > pc["max_frac_grupo"] * n].sum()),
                "frac_entrenamiento": round(float(frac_glob["entrenamiento"]), 4), "frac_validacion": round(float(frac_glob["validacion"]), 4),
                "frac_prueba": round(float(frac_glob["prueba"]), 4), "min_clase_val_prueba": int(tab[["validacion", "prueba"]].to_numpy().min()),
                "error_max_clase_pp": round(err_pp, 2), "hamming_min_entre_particiones": m["hamming_min_cruce"],
                "coseno_max_entre_particiones": round(m["coseno_max_cruce"], 4), "factible": all(crit.values())}
        for t in hams:
            fila[f"cruz_phash_le{t}"] = m["cruz_phash"][t]
        for u in coss:
            fila[f"cruz_coseno_ge{u}"] = m["cruz_coseno"][u]
        filas.append(fila)
        resultados.append((d, tab, crit))
        print(f"[particion] pHash<={t_h} coseno>={u_c}: mayor grupo {fila['mayor_grupo']}, train/val/prueba = "
              f"{fila['frac_entrenamiento']:.3f}/{fila['frac_validacion']:.3f}/{fila['frac_prueba']:.3f}, error máx por clase {err_pp:.2f} pp, "
              f"mín por clase val/prueba {fila['min_clase_val_prueba']}, Hamming mín entre particiones {m['hamming_min_cruce']}, "
              f"coseno máx {m['coseno_max_cruce']:.3f}, factible={fila['factible']} {crit}", flush=True)

    comp = pd.DataFrame(filas)
    comp.to_csv(ruta(cfg, "comparacion_umbrales", crear=True), index=False)
    factibles = [i for i, f in enumerate(filas) if f["factible"]]
    if not factibles:
        raise SystemExit("Ninguna combinación de umbrales es factible; revise particion.candidatos / factibilidad en la config")
    k = factibles[0]
    d, tab, _ = resultados[k]
    elegido = {"phash": filas[k]["phash"], "coseno": filas[k]["coseno"], "exif_segundos": cfg["duplicados"]["exif"]["segundos_max"],
               "max_frac_grupo": pc["max_frac_grupo"],
               "motivo": "primera combinación factible en el orden de particion.candidatos (de más a menos protectora)"}
    ruta(cfg, "umbral_elegido").write_text(json.dumps(elegido, indent=2, ensure_ascii=False), encoding="utf-8")
    inv["grupo_id"] = d["grupo_id"].to_numpy()
    inv["tamano_grupo"] = inv.groupby("grupo_id")["id"].transform("size")
    inv.to_csv(ruta(cfg, "inventario"), index=False)
    out = d[["id", "clase", "grupo_id", "particion"]]
    out.to_csv(ruta(cfg, "particion", crear=True), index=False)
    assert out.groupby("grupo_id")["particion"].nunique().max() == 1, "un grupo cruza particiones"
    print(f"\n[particion] ELEGIDA: pHash <= {elegido['phash']}, coseno >= {elegido['coseno']} (semilla {pc['semilla']})")
    tab["total"] = tab.sum(axis=1)
    tab.loc["TOTAL"] = tab.sum()
    print(tab.to_string())


if __name__ == "__main__":
    main()
