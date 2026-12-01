"""Búsqueda de hiperparámetros de una familia de modelos (objetivo: MASE medio entre rutas en VALIDACIÓN).

- mlp, rnn: búsqueda aleatoria (Bergstra y Bengio, 2012, JMLR 13, 281-305) con el presupuesto y los espacios de
  `busqueda` en configs/modelos.yaml. Todas las familias usan la misma semilla de búsqueda.
- lineal: rejilla de alpha. ets: rejilla de tendencia x estacionalidad x ventana.
Solo se evalúa la validación (no se calcula nada sobre prueba). Las configuraciones se reparten en procesos.

Salidas: resultados/busqueda_<modelo>.csv, configs/mejor_<modelo>.yaml (config completa con la mejor combinación) y
resultados/presupuesto_busqueda.json (configuraciones y tiempo por familia).

Uso: python modulo1_demanda/src/buscar.py --modelo mlp [--set busqueda.presupuesto.mlp=10]
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import comun
import paralelo
from common import configuracion

FAMILIAS = ["mlp", "rnn", "lineal", "ets"]


def muestrear(espacio, rng):
    """Una configuración aleatoria {clave: valor} del espacio (las claves se recorren en el orden del YAML)."""
    cambios = {}
    for k, e in espacio.items():
        if e["tipo"] == "elegir":
            v = e["valores"][int(rng.integers(len(e["valores"])))]
        elif e["tipo"] == "logunif":
            v = float(np.exp(rng.uniform(np.log(e["min"]), np.log(e["max"]))))
        elif e["tipo"] == "unif":
            v = float(rng.uniform(e["min"], e["max"]))
        else:
            raise ValueError(f"tipo de espacio desconocido: {e['tipo']}")
        cambios[k] = v
    return cambios


def candidatos(cfg, modelo):
    """Lista de dicts de cambios a la config, una por configuración a probar."""
    cb = cfg["busqueda"]
    if modelo in ("mlp", "rnn"):
        rng = np.random.default_rng(int(cb["semilla"]))
        return [muestrear(cb["espacios"][modelo], rng) for _ in range(int(cb["presupuesto"][modelo]))]
    if modelo == "lineal":
        return [{"lineal.alphas": [a]} for a in cb["lineal"]["alphas"]]
    if modelo == "ets":
        g = cb["ets"]
        return [{"ets.tendencia": t["tendencia"], "ets.amortiguada": t["amortiguada"], "ets.estacionalidad": e,
                 "ets.n_dias_historia": v} for t, e, v in itertools.product(g["tendencias"], g["estacionalidades"], g["ventanas"])]
    raise ValueError(f"familia sin búsqueda: {modelo}")


def buscar(cfg, modelo, verbose=True):
    """Corre la búsqueda. Devuelve (DataFrame de resultados, config completa de la mejor, dict de presupuesto)."""
    cands = candidatos(cfg, modelo)
    nproc = int(cfg["busqueda"]["n_workers"])
    hilos = int(cfg["busqueda"]["hilos_por_worker"])
    tareas = []
    for i, c in enumerate(cands):
        # Se paraleliza por configuración (n_workers procesos x hilos_por_worker hilos de torch), no dentro de cada ajuste
        extra = {"hilos_torch": hilos, **({"ets.n_jobs": 1} if modelo == "ets" else {})}
        tareas.append({"cfg": configuracion.aplicar_dict(cfg, {**c, **extra}), "modelo": modelo,
                       "particiones": ["validacion"], "id": f"{modelo} {i + 1}/{len(cands)}"})
    t0 = time.perf_counter()
    res = paralelo.mapear(tareas, nproc)
    pared = time.perf_counter() - t0
    filas = []
    for i, (c, r) in enumerate(zip(cands, res)):
        fila = {"configuracion": i, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in c.items()}}
        if "error" in r:
            fila.update(mase_validacion=np.nan, mae_validacion=np.nan, epoca_elegida=np.nan, parametros_entrenables=np.nan,
                        tiempo_s=np.nan, error=r["error"])
        else:
            ag = r["metricas"]["validacion"]["agregado"]
            fila.update(mase_validacion=ag["MASE"], mae_validacion=ag["MAE"], epoca_elegida=r["info"]["epoca_elegida"],
                        parametros_entrenables=r["info"]["n_parametros_entrenables"], tiempo_s=sum(r["tiempos"].values()), error="")
        filas.append(fila)
        if verbose:
            print(f"  [{modelo}] config {i + 1}/{len(cands)}: MASE val = {fila['mase_validacion']:.4f}  {c}", flush=True)
    df = pd.DataFrame(filas)
    if df["mase_validacion"].isna().all():
        raise RuntimeError(f"todas las configuraciones de {modelo} fallaron: {df['error'].iloc[0]}")
    mejor_i = int(df["mase_validacion"].idxmin())
    mejor = configuracion.aplicar_dict(cfg, cands[mejor_i])
    presupuesto = {"n_configuraciones": len(cands), "tiempo_pared_s": round(pared, 1),
                   "tiempo_cpu_total_s": round(float(df["tiempo_s"].sum()), 1), "n_procesos": nproc,
                   "semilla_busqueda": int(cfg["busqueda"]["semilla"]), "mejor_configuracion": mejor_i,
                   "mejor_mase_validacion": float(df["mase_validacion"].min())}
    return df, mejor, presupuesto


def guardar_busqueda(cfg, modelo, df, mejor, presupuesto):
    res = comun.RAIZ / cfg["salidas"]["dir_resultados"]
    res.mkdir(parents=True, exist_ok=True)
    df.to_csv(res / f"busqueda_{modelo}.csv", index=False, encoding="utf-8")
    ruta_cfg = comun.RAIZ / "modulo1_demanda" / "configs" / f"mejor_{modelo}.yaml"
    configuracion.guardar_yaml(mejor, ruta_cfg, f"Mejor configuración de {modelo} según el MASE de validación "
                               f"(src/buscar.py, {presupuesto['n_configuraciones']} configuraciones).\n"
                               "Se usa con: --config modulo1_demanda/configs/" + f"mejor_{modelo}.yaml")
    rp = res / "presupuesto_busqueda.json"
    todo = comun.leer_json(rp) if rp.exists() else {}
    todo[modelo] = presupuesto
    comun.guardar_json(todo, rp)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, choices=FAMILIAS)
    configuracion.agregar_argumentos(ap, "modulo1_demanda/configs/modelos.yaml")
    a = ap.parse_args(argv)
    ruta = Path(a.config)
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    df, mejor, pres = buscar(cfg, a.modelo)
    guardar_busqueda(cfg, a.modelo, df, mejor, pres)
    print(f"Mejor configuración {pres['mejor_configuracion']} (MASE validación {pres['mejor_mase_validacion']:.4f}); "
          f"{pres['n_configuraciones']} configuraciones en {pres['tiempo_pared_s']} s")


if __name__ == "__main__":
    main()
