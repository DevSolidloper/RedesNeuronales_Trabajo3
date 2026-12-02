"""Entrena la configuración final de una red (cnn_cero o transfer) con varias semillas y resume la variabilidad.

Cada semilla se agrega a resultados/modelos/semillas_<modelo>.csv apenas termina (se puede interrumpir y reanudar:
las semillas ya registradas no se repiten). Al final escribe semillas_<modelo>_resumen.json (media, desviación
estándar, mejor y peor) y la figura figures/m2_semillas_boxplot.png con todas las redes que tengan semillas.

Cuando están todas las semillas, el modelo final (models/m2_<modelo>.pt y resultados/modelos/<modelo>/) es el de la semilla con
la MEDIANA del F1 macro de validación: se elige con validación, nunca con la prueba, y no es la mejor corrida.

Uso: python modulo2_conduccion/src/semillas.py --modelo cnn_cero --config modulo2_conduccion/configs/mejor_cnn_cero.yaml --n 30
"""
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from common.reproducibilidad import fijar_semilla  # noqa: E402

METRICAS = ["validacion_f1_macro", "prueba_f1_macro", "prueba_exactitud", "tiempo_s"]


def resumir(cfg, cfg_datos):
    """Resumen JSON por modelo y diagrama de caja del F1 macro de prueba (con la logística como línea de referencia)."""
    carpeta = RAIZ / cfg["rutas"]["resultados"]
    datos, etiquetas = [], []
    for m in ("cnn_cero", "transfer"):
        f = carpeta / f"semillas_{m}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        res = {"modelo": m, "n_semillas": int(len(d)), "parametros_entrenables": int(d["parametros_entrenables"].iloc[0]),
               "estadisticas": {c: {"media": float(d[c].mean()), "desv_est": float(d[c].std(ddof=1)) if len(d) > 1 else 0.0,
                                    "mejor": float(d[c].max() if c != "tiempo_s" else d[c].min()),
                                    "peor": float(d[c].min() if c != "tiempo_s" else d[c].max())} for c in METRICAS}}
        (carpeta / f"semillas_{m}_resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        datos.append(d["prueba_f1_macro"].to_numpy())
        etiquetas.append(f"{m}\n({len(d)} semillas)")
    if not datos:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.boxplot(datos, tick_labels=etiquetas, widths=0.4)
    f_log = carpeta / "logistica" / "metricas.json"
    if f_log.exists():
        v = json.loads(f_log.read_text(encoding="utf-8"))["prueba"]["f1_macro"]
        ax.axhline(v, color="#d62728", ls="--", label=f"logística (determinista): {v:.3f}")
        ax.legend(fontsize=8)
    ax.set_ylabel("F1 macro en prueba")
    ax.set_title("Variabilidad entre semillas — Módulo 2", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(ruta(cfg_datos, "figuras") / "m2_semillas_boxplot.png", dpi=130)
    plt.close(fig)


def main():
    ap = argumentos(__doc__)
    ap.add_argument("--modelo", required=True, choices=["cnn_cero", "transfer"])
    ap.add_argument("--n", type=int, default=30, help="número de semillas (1..n)")
    ap.add_argument("--solo-resumen", action="store_true")
    args = ap.parse_args()
    cfg, cfg_datos = cargar_configs(args)
    carpeta = RAIZ / cfg["rutas"]["resultados"]
    archivo = carpeta / f"semillas_{args.modelo}.csv"
    if not args.solo_resumen:
        torch.set_num_threads(cfg["comun"]["hilos"])
        hechas = set(pd.read_csv(archivo)["semilla"]) if archivo.exists() else set()
        datos = cargar_particiones(cfg, cfg_datos, cfg[args.modelo]["lado"])
        cache = preparar_cache(cfg, datos) if args.modelo == "transfer" and cfg["transfer"].get("cache_activaciones") else None
        for s in range(1, args.n + 1):
            if s in hechas:
                continue
            c = copy.deepcopy(cfg)
            c["comun"]["semilla"] = s
            fijar_semilla(s, c["comun"]["determinista"])
            t0 = time.perf_counter()
            m = entrenar(c, cfg_datos, args.modelo, f"tmp_{args.modelo}_s{s}", datos, cache, True)
            fila = {"semilla": s, "mejor_epoca": m["mejor_epoca"], "epocas_corridas": m["epocas_corridas"],
                    "parametros_entrenables": m["parametros_entrenables"], "validacion_f1_macro": m["validacion"]["f1_macro"],
                    "validacion_exactitud": m["validacion"]["exactitud"], "prueba_f1_macro": m["prueba"]["f1_macro"],
                    "prueba_exactitud": m["prueba"]["exactitud"], "tiempo_s": round(time.perf_counter() - t0, 1),
                    "dispositivo": str(c["comun"].get("dispositivo", "cpu"))}
            pd.DataFrame([fila]).to_csv(archivo, mode="a", header=not archivo.exists(), index=False)
            print(f"[semillas] {args.modelo} semilla {s}: F1 val {fila['validacion_f1_macro']:.4f}, F1 prueba {fila['prueba_f1_macro']:.4f} ({fila['tiempo_s']:.0f} s)", flush=True)
        finalizar(cfg, args.modelo, args.n)
    resumir(cfg, cfg_datos)


def finalizar(cfg, modelo, n):
    """Deja como modelo final el de la semilla mediana en validación y borra los temporales de las demás."""
    carpeta, modelos = RAIZ / cfg["rutas"]["resultados"], RAIZ / cfg["rutas"]["modelos"]
    d = pd.read_csv(carpeta / f"semillas_{modelo}.csv")
    if len(d) < n:
        return
    orden = d.sort_values("validacion_f1_macro").reset_index(drop=True)
    elegida = int(orden.loc[(len(orden) - 1) // 2, "semilla"])
    origen = carpeta / f"tmp_{modelo}_s{elegida}"
    if origen.exists():
        destino = carpeta / modelo
        shutil.rmtree(destino, ignore_errors=True)
        shutil.copytree(origen, destino)
        shutil.copyfile(modelos / f"m2_tmp_{modelo}_s{elegida}.pt", modelos / f"m2_{modelo}.pt")
        (destino / "semilla_final.json").write_text(json.dumps({"semilla": elegida, "criterio": "mediana del F1 macro de validación"}, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in d["semilla"]:
        shutil.rmtree(carpeta / f"tmp_{modelo}_s{int(s)}", ignore_errors=True)
        (modelos / f"m2_tmp_{modelo}_s{int(s)}.pt").unlink(missing_ok=True)
    d["es_final"] = d["semilla"] == elegida
    d.to_csv(carpeta / f"semillas_{modelo}.csv", index=False)
    print(f"[semillas] {modelo}: modelo final = semilla {elegida} (mediana de validación)", flush=True)


if __name__ == "__main__":
    main()
