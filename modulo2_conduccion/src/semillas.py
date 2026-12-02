"""Entrena la configuración final de una red (cnn_cero o transfer) con varias semillas y resume la variabilidad.

Cada semilla se agrega a resultados/modelos/semillas_<modelo>.csv apenas termina (se puede interrumpir y reanudar:
las semillas ya registradas no se repiten). Al final escribe semillas_<modelo>_resumen.json (media, desviación
estándar, mejor y peor) y la figura figures/m2_semillas_boxplot.png con todas las redes que tengan semillas.

Uso: python modulo2_conduccion/src/semillas.py --modelo cnn_cero --n 30 [--set comun.dispositivo=mps --set comun.determinista=false]
"""
import copy
import json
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
        for s in range(1, args.n + 1):
            if s in hechas:
                continue
            c = copy.deepcopy(cfg)
            c["comun"]["semilla"] = s
            fijar_semilla(s, c["comun"]["determinista"])
            t0 = time.perf_counter()
            m = entrenar_red(c, cfg_datos, args.modelo, f"semillas_tmp_{args.modelo}", datos=datos, guardar_modelo=False)
            fila = {"semilla": s, "mejor_epoca": m["mejor_epoca"], "epocas_corridas": m["epocas_corridas"],
                    "parametros_entrenables": m["parametros_entrenables"], "validacion_f1_macro": m["validacion"]["f1_macro"],
                    "validacion_exactitud": m["validacion"]["exactitud"], "prueba_f1_macro": m["prueba"]["f1_macro"],
                    "prueba_exactitud": m["prueba"]["exactitud"], "tiempo_s": round(time.perf_counter() - t0, 1),
                    "dispositivo": str(c["comun"].get("dispositivo", "cpu"))}
            pd.DataFrame([fila]).to_csv(archivo, mode="a", header=not archivo.exists(), index=False)
            print(f"[semillas] {args.modelo} semilla {s}: F1 val {fila['validacion_f1_macro']:.4f}, F1 prueba {fila['prueba_f1_macro']:.4f} ({fila['tiempo_s']:.0f} s)", flush=True)
    resumir(cfg, cfg_datos)


if __name__ == "__main__":
    main()
