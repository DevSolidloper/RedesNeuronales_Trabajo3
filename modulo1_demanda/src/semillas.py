"""Entrena una red (mlp o rnn) con su mejor configuración y muchas semillas; guarda métricas y el modelo final.

Evalúa cada semilla en validación, prueba y prueba fuera de tiempo. El modelo final es la semilla con la MEDIANA del MASE de
validación (con 30 semillas, la 15.ª de menor a mayor): se elige con validación, nunca mirando la prueba. Se reentrena esa
semilla en este proceso (resultado idéntico, hilos fijos) y se guarda como models/<modelo>_final.pt y .json.

Salidas: resultados/semillas_<modelo>.csv (una fila por semilla), resultados/semillas_<modelo>_detalle.json (métricas completas
por semilla), models/<modelo>_final.*, resultados/{predicciones,metricas,historia}_<modelo>_final.*

Uso: python modulo1_demanda/src/semillas.py --modelo mlp   (usa configs/mejor_<modelo>.yaml por defecto)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import comun
import entrenar
import paralelo
from common import configuracion

METRICAS = ["MAE", "RMSE", "MASE", "sesgo", "cobertura_p90", "pinball", "pinball_escalado"]
PARTICIONES = ["validacion", "prueba", "prueba_fuera_de_tiempo"]


def fila_metricas(r, prefijos=PARTICIONES):
    """Dict plano {particion_metrica: valor} con las métricas agregadas de un resultado de tarea."""
    return {f"{p}_{m}": r["metricas"][p]["agregado"][m] for p in prefijos for m in METRICAS if p in r["metricas"]}


def correr_semillas(cfg, modelo, semillas, particiones=PARTICIONES, etiqueta_cfg=None, extra=None):
    """Una tarea por semilla (en paralelo). Devuelve (DataFrame, {semilla: métricas completas}, tiempo de pared)."""
    tareas = [{"cfg": configuracion.aplicar_dict(cfg, {"semilla": int(s), **(extra or {})}), "modelo": modelo,
               "particiones": list(particiones), "id": f"{modelo} semilla {s}"} for s in semillas]
    t0 = time.perf_counter()
    res = paralelo.mapear(tareas, int(cfg["paralelo"]["n_procesos"]))
    pared = time.perf_counter() - t0
    filas, detalle = [], {}
    for s, r in zip(semillas, res):
        if "error" in r:
            raise RuntimeError(f"semilla {s}: {r['error']}")
        filas.append({"semilla": int(s), "epoca_elegida": r["info"]["epoca_elegida"],
                      "parametros_entrenables": r["info"]["n_parametros_entrenables"],
                      "tiempo_entrenamiento_s": r["tiempos"].get("entrenamiento", 0.0), **fila_metricas(r, particiones)})
        detalle[str(s)] = r["metricas"]
    return pd.DataFrame(filas), detalle, pared


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, choices=["mlp", "rnn"])
    configuracion.agregar_argumentos(ap, None)
    a = ap.parse_args(argv)
    ruta = Path(a.config or f"modulo1_demanda/configs/mejor_{a.modelo}.yaml")
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    ejecutar_semillas(cfg, a.modelo)


def ejecutar_semillas(cfg, modelo, verbose=True):
    semillas = cfg["semillas"]["lista"]
    df, detalle, pared = correr_semillas(cfg, modelo, semillas)
    orden = df.sort_values("validacion_MASE")
    elegida = int(orden.iloc[(len(orden) - 1) // 2]["semilla"])      # mediana del MASE de validación
    df["es_final"] = df["semilla"] == elegida
    res = comun.RAIZ / cfg["salidas"]["dir_resultados"]
    res.mkdir(parents=True, exist_ok=True)
    df.to_csv(res / f"semillas_{modelo}.csv", index=False, encoding="utf-8")
    comun.guardar_json({"modelo": modelo, "semillas": semillas, "semilla_final": elegida, "tiempo_pared_s": round(pared, 1),
                        "metricas_por_semilla": detalle}, res / f"semillas_{modelo}_detalle.json")
    cfg_f = configuracion.aplicar_dict(cfg, {"semilla": elegida})
    out = entrenar.ejecutar(cfg_f, modelo, "final", verbose=False)
    previo = float(df.loc[df["semilla"] == elegida, "validacion_MASE"].iloc[0])
    ahora = out["metricas"]["validacion"]["agregado"]["MASE"]
    if verbose:
        print(f"[{modelo}] {len(semillas)} semillas en {pared:.0f} s; semilla final {elegida} (MASE val {previo:.4f}; "
              f"reentrenada {ahora:.4f}, diferencia {abs(previo - ahora):.2e})", flush=True)
    return {"semilla_final": elegida, "tiempo_pared_s": pared, "dif_reentrenamiento": abs(previo - ahora)}


if __name__ == "__main__":
    main()
