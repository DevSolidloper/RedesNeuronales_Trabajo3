"""Búsqueda aleatoria de hiperparámetros de una red del Módulo 2 (cnn_cero o transfer) con presupuesto registrado.

La configuración 0 es la base de configs/modelos.yaml; las demás se muestrean de busqueda.espacios.<modelo>. Cada una se entrena
con busqueda.epocas épocas como máximo y se compara por F1 macro de validación (la prueba no interviene). Salidas:
resultados/modelos/busqueda_<modelo>.csv, resultados/modelos/presupuesto_busqueda.json, configs/mejor_<modelo>.yaml y
figures/m2_busqueda.png.

Uso: python modulo2_conduccion/src/buscar.py --modelo cnn_cero [--set busqueda.presupuesto.cnn_cero=12]
"""
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ, ruta
from datos_imagenes import argumentos, cargar_configs, cargar_particiones
from entrenar import entrenar_red
from transfer_cache import entrenar_transfer_cache, preparar_cache


def entrenar(cfg, cfg_datos, modelo, nombre, datos, cache, guardar_modelo):
    """Entrena una corrida: ajuste fino sobre activaciones en caché si transfer.cache_activaciones, o entrenamiento completo."""
    if cache is not None:
        return entrenar_transfer_cache(cfg, cfg_datos, nombre, cache, guardar_modelo)
    return entrenar_red(cfg, cfg_datos, modelo, nombre, datos=datos, guardar_modelo=guardar_modelo)

sys.path.insert(0, str(RAIZ))
from common import configuracion  # noqa: E402
from common.reproducibilidad import fijar_semilla  # noqa: E402


def muestrear(espacio, rng):
    out = {}
    for clave, e in espacio.items():
        if e["tipo"] == "elegir":
            out[clave] = e["valores"][int(rng.integers(len(e["valores"])))]
        elif e["tipo"] == "logunif":
            out[clave] = float(math.exp(rng.uniform(math.log(e["min"]), math.log(e["max"]))))
        else:
            raise ValueError(e["tipo"])
    return out


def figura(cfg, cfg_datos):
    carpeta = RAIZ / cfg["rutas"]["resultados"]
    fig, ejes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    hay = False
    for ax, m in zip(ejes, ("cnn_cero", "transfer")):
        f = carpeta / f"busqueda_{m}.csv"
        if not f.exists():
            ax.axis("off")
            continue
        d = pd.read_csv(f).sort_values("validacion_f1_macro", ascending=False).reset_index(drop=True)
        colores = ["#7f7f7f" if c == 0 else "#1f77b4" for c in d["configuracion"]]
        colores[0] = "#d62728"
        ax.bar(range(len(d)), d["validacion_f1_macro"], color=colores)
        ax.set_xticks(range(len(d)), [str(c) for c in d["configuracion"]])
        ax.set_xlabel("configuración (0 = base; rojo = elegida)")
        ax.set_title(f"{m}: {len(d)} configuraciones, {d['tiempo_s'].sum():.0f} s", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
        hay = True
    ejes[0].set_ylabel("F1 macro de validación")
    if hay:
        fig.tight_layout()
        fig.savefig(ruta(cfg_datos, "figuras") / "m2_busqueda.png", dpi=130)
    plt.close(fig)


def cerrar(cfg, cfg_datos, m, filas, mejor, pared):
    """Guarda configs/mejor_<modelo>.yaml, el presupuesto y la figura a partir de las configuraciones evaluadas."""
    b, carpeta = cfg["busqueda"], RAIZ / cfg["rutas"]["resultados"]
    final = configuracion.aplicar_dict(cfg, {**mejor[2], "entrenamiento.epocas": b["epocas_final"], "entrenamiento.paciencia": b["paciencia_final"]})
    configuracion.guardar_yaml(final, RAIZ / "modulo2_conduccion" / "configs" / f"mejor_{m}.yaml",
                               f"Mejor configuración de {m} según el F1 macro de validación (src/buscar.py, {len(filas)} configuraciones).")
    fp = carpeta / "presupuesto_busqueda.json"
    todo = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
    todo[m] = {"metodo": "búsqueda aleatoria; la configuración 0 es la base", "n_configuraciones": len(filas), "epocas_por_configuracion": b["epocas"],
               "tiempo_pared_s": round(pared, 1), "semilla_busqueda": b["semilla"], "mejor_configuracion": mejor[1],
               "mejor_f1_validacion": mejor[0], "cambios": mejor[2], "dispositivo": str(cfg["comun"].get("dispositivo", "cpu"))}
    fp.write_text(json.dumps(todo, indent=2, ensure_ascii=False), encoding="utf-8")
    figura(cfg, cfg_datos)
    print(f"[buscar] {m}: mejor configuración {mejor[1]} (F1 val {mejor[0]:.4f}); {len(filas)} configuraciones en {pared:.0f} s", flush=True)


def cerrar_desde_csv(cfg, cfg_datos, m):
    d = pd.read_csv(RAIZ / cfg["rutas"]["resultados"] / f"busqueda_{m}.csv")
    fijas = {"configuracion", "validacion_f1_macro", "validacion_exactitud", "mejor_epoca", "parametros_entrenables", "tiempo_s"}
    r = d.loc[d["validacion_f1_macro"].idxmax()]
    cambios = {}
    for k in d.columns:
        if k in fijas or pd.isna(r[k]):
            continue
        v = r[k]
        cambios[k] = json.loads(v) if isinstance(v, str) and v.startswith("[") else (v.item() if hasattr(v, "item") else v)
    for k, e in cfg["busqueda"]["espacios"][m].items():      # los enteros leídos como float vuelven a su tipo
        if k in cambios and e["tipo"] == "elegir" and all(isinstance(x, int) for x in e["valores"]):
            cambios[k] = int(cambios[k])
    cerrar(cfg, cfg_datos, m, d.to_dict("records"), (float(r["validacion_f1_macro"]), int(r["configuracion"]), cambios), float(d["tiempo_s"].sum()))


def main():
    ap = argumentos(__doc__)
    ap.add_argument("--modelo", required=True, choices=["cnn_cero", "transfer"])
    ap.add_argument("--desde-csv", action="store_true", help="no entrena: cierra la búsqueda con las configuraciones ya registradas en busqueda_<modelo>.csv")
    args = ap.parse_args()
    cfg, cfg_datos = cargar_configs(args)
    b, m = cfg["busqueda"], args.modelo
    if args.desde_csv:
        cerrar_desde_csv(cfg, cfg_datos, m)
        return
    torch.set_num_threads(cfg["comun"]["hilos"])
    rng = np.random.default_rng(int(b["semilla"]))
    datos = cargar_particiones(cfg, cfg_datos, cfg[m]["lado"])
    cache = preparar_cache(cfg, datos) if m == "transfer" and cfg["transfer"].get("cache_activaciones") else None
    carpeta = RAIZ / cfg["rutas"]["resultados"]
    filas, mejor, t_ini = [], None, time.perf_counter()
    for i in range(int(b["presupuesto"][m])):
        cambios = {} if i == 0 else muestrear(b["espacios"][m], rng)
        c = configuracion.aplicar_dict(cfg, {**cambios, "entrenamiento.epocas": b["epocas"], "entrenamiento.paciencia": b["paciencia"],
                                             "comun.semilla": b["semilla"]})
        fijar_semilla(b["semilla"], c["comun"]["determinista"])
        t0 = time.perf_counter()
        r = entrenar(c, cfg_datos, m, f"tmp_busqueda_{m}", datos, cache, False)
        fila = {"configuracion": i, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in cambios.items()},
                "validacion_f1_macro": r["validacion"]["f1_macro"], "validacion_exactitud": r["validacion"]["exactitud"],
                "mejor_epoca": r["mejor_epoca"], "parametros_entrenables": r["parametros_entrenables"], "tiempo_s": round(time.perf_counter() - t0, 1)}
        filas.append(fila)
        pd.DataFrame(filas).to_csv(carpeta / f"busqueda_{m}.csv", index=False)
        print(f"[buscar] {m} config {i}: F1 val {fila['validacion_f1_macro']:.4f} ({fila['tiempo_s']:.0f} s) {cambios}", flush=True)
        if mejor is None or fila["validacion_f1_macro"] > mejor[0]:
            mejor = (fila["validacion_f1_macro"], i, cambios)
    cerrar(cfg, cfg_datos, m, filas, mejor, time.perf_counter() - t_ini)


if __name__ == "__main__":
    main()
