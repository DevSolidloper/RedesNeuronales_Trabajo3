"""Genera resultados/comparacion_modelos.md a partir de los resultados guardados (todo el texto sale de los números).

Uso: python modulo1_demanda/src/reporte.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import comun
import datos_modelo as dm
from common import configuracion

MODELOS = ["ingenuo_estacional", "lineal", "ets", "mlp", "rnn"]
REDES = ["mlp", "rnn"]
NOMBRE = {"ingenuo_estacional": "Ingenuo estacional", "lineal": "Ridge (lineal)", "ets": "ETS (Holt-Winters)",
          "mlp": "MLP", "rnn": "RNN"}
PARTS = [("prueba", "Prueba (jul-dic 2023)"), ("prueba_fuera_de_tiempo", "Prueba fuera de tiempo (2025-01 a 2026-03)")]
METS = [("MAE", 1), ("RMSE", 1), ("MASE", 3), ("sesgo", 1), ("cobertura_p90", 3), ("pinball", 1)]


def _tabla(cab, filas):
    t = ["| " + " | ".join(cab) + " |", "|" + "|".join(["---"] * len(cab)) + "|"]
    t += ["| " + " | ".join(str(c) for c in f) + " |" for f in filas]
    return "\n".join(t)


def _ms(x, d):
    x = np.asarray(x, float)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


def construir(cfg):
    res = comun.RAIZ / cfg["salidas"]["dir_resultados"]
    mdl = comun.RAIZ / cfg["salidas"]["dir_modelos"]

    def leer(n):
        r = res / n
        return comun.leer_json(r) if r.exists() else None

    pres = leer("presupuesto_busqueda.json") or {}
    final = {m: leer(f"metricas_{m}_final.json") for m in MODELOS}
    base = {m: leer(f"metricas_{m}_base.json") for m in MODELOS}
    meta = {m: (comun.leer_json(mdl / f"{m}_final.json") if (mdl / f"{m}_final.json").exists() else None) for m in MODELOS}
    sem = {m: (pd.read_csv(res / f"semillas_{m}.csv") if (res / f"semillas_{m}.csv").exists() else None) for m in REDES}
    det = {m: leer(f"semillas_{m}_detalle.json") for m in REDES}
    rutas = list(next(v for v in final.values() if v)["prueba"]["por_ruta"]) if any(final.values()) else []
    L = ["# Comparación de modelos — Módulo 1 (pronóstico de demanda a 30 días)\n",
         "Generado por `src/reporte.py` desde los archivos de `resultados/` y `models/` (todas las cifras salen de ellos). "
         "Particiones: entrenamiento 2021-2022, validación ene-jun 2023 (elige hiperparámetros), prueba jul-dic 2023 y prueba fuera de "
         "tiempo 2025-01 a 2026-03 (sin reentrenar). Orígenes diarios (`paso_origen`); los 30 objetivos de cada origen caen dentro de la "
         "partición, por lo que las muestras de un mismo origen y de orígenes vecinos están muy solapadas: las diferencias pequeñas entre "
         "modelos no son concluyentes. Los días con anomalías enmascaradas y los de periodos incompletos no entran a ninguna métrica.\n"]

    # ---- Resumen generado ----
    resumen = []
    for p, nombre in PARTS:
        celdas = {}
        for m in MODELOS:
            if m in REDES and sem[m] is not None:
                celdas[m] = float(sem[m][f"{p}_MASE"].mean())
            elif final[m]:
                celdas[m] = final[m][p]["agregado"]["MASE"]
        if celdas:
            orden = sorted(celdas.items(), key=lambda kv: kv[1])
            resumen.append(f"- {nombre}: menor MASE medio = {NOMBRE[orden[0][0]]} ({orden[0][1]:.3f}); orden: "
                           + " < ".join(f"{NOMBRE[m]} {v:.3f}" for m, v in orden) + " (redes: media de las semillas).")
    ing = final.get("ingenuo_estacional")
    if ing:
        resumen.append(f"- Referencia: el ingenuo estacional tiene MASE {ing['prueba']['agregado']['MASE']:.3f} en prueba y "
                       f"{ing['prueba_fuera_de_tiempo']['agregado']['MASE']:.3f} fuera de tiempo.")
    for m in REDES:
        if sem[m] is not None:
            d = sem[m]
            resumen.append(f"- {NOMBRE[m]}: MASE de prueba por semilla entre {d['prueba_MASE'].min():.3f} y {d['prueba_MASE'].max():.3f} "
                           f"(desv. est. {d['prueba_MASE'].std(ddof=1):.3f}, {len(d)} semillas); fuera de tiempo entre "
                           f"{d['prueba_fuera_de_tiempo_MASE'].min():.3f} y {d['prueba_fuera_de_tiempo_MASE'].max():.3f}.")
    L += ["## Resumen\n", "\n".join(resumen) + "\n"]

    # ---- Tablas principales ----
    for p, nombre in PARTS:
        L.append(f"## {nombre}\n")
        filas = []
        for m in MODELOS:
            if m in REDES and sem[m] is not None:
                d = sem[m]
                fila = [NOMBRE[m] + f" (media ± desv. est., {len(d)} semillas)"] + [_ms(d[f"{p}_{k}"], dd) for k, dd in METS]
                fila += [f"{d[f'{p}_MASE'].min():.3f} / {d[f'{p}_MASE'].max():.3f}"]
                par = int(d["parametros_entrenables"].iloc[0])
                t_ent = f"{d['tiempo_entrenamiento_s'].mean():.1f} por semilla"
            elif final[m]:
                a = final[m][p]["agregado"]
                fila = [NOMBRE[m] + " (determinista, una corrida)"] + [f"{a[k]:.{dd}f}" for k, dd in METS] + ["—"]
                par = meta[m]["n_parametros_entrenables"] if meta[m] else "—"
                tt = meta[m]["tiempos_s"] if meta[m] else {}
                t_ent = f"{tt.get('entrenamiento', 0) + tt.get('prediccion', 0):.1f}"
            else:
                continue
            pb = pres.get(m)
            fila += [par, pb["n_configuraciones"] if pb else "—", f"{pb['tiempo_pared_s']:.0f}" if pb else "—", t_ent]
            filas.append(fila)
        L.append(_tabla(["Modelo", "MAE", "RMSE", "MASE", "Sesgo (ŷ−y)", "Cobertura P90", "Pinball 0.9", "MASE mejor / peor semilla",
                         "Parámetros entrenables", "Configuraciones probadas", "Búsqueda (s, pared)", "Entrenamiento o predicción (s)"], filas))
        L.append("\nMAE, RMSE, sesgo y pinball en pasajeros por día (agregados entre rutas); MASE = media entre rutas; cobertura = "
                 "fracción de objetivos con y ≤ q90 (nominal 0.90). El cuantil del ingenuo, Ridge y ETS es empírico, calibrado en "
                 "validación. El tiempo de predicción de ETS incluye todos sus ajustes (uno por ruta y origen).\n")

        L.append(f"### MASE por ruta — {nombre}\n")
        filas = []
        for m in MODELOS:
            if m in REDES and det[m]:
                v = [np.mean([x[p]["por_ruta"][r]["MASE"] for x in det[m]["metricas_por_semilla"].values()]) for r in rutas]
            elif final[m]:
                v = [final[m][p]["por_ruta"][r]["MASE"] for r in rutas]
            else:
                continue
            filas.append([NOMBRE[m] + (" (media de semillas)" if m in REDES else "")] + [f"{x:.3f}" for x in v])
        L.append(_tabla(["Modelo"] + rutas, filas) + "\n")

        L.append(f"### MAE por bloque de horizonte — {nombre}\n")
        bloques = cfg["muestras"]["bloques_horizonte"]
        filas = []
        for m in MODELOS:
            ks = [f"{a}-{b}" for a, b in bloques]
            if m in REDES and det[m]:
                v = [np.mean([x[p]["por_bloque"][k]["MAE"] for x in det[m]["metricas_por_semilla"].values()]) for k in ks]
            elif final[m]:
                v = [final[m][p]["por_bloque"][k]["MAE"] for k in ks]
            else:
                continue
            filas.append([NOMBRE[m] + (" (media de semillas)" if m in REDES else "")] + [f"{x:.1f}" for x in v])
        L.append(_tabla(["Modelo"] + [f"h = {a}-{b}" for a, b in bloques], filas) + "\n")

    # ---- Modelos base ----
    if any(base.values()):
        L.append("## Modelos base (config por defecto, una semilla)\n")
        filas = []
        for m in MODELOS:
            if base[m]:
                for p, _ in PARTS:
                    a = base[m][p]["agregado"]
                    filas.append([NOMBRE[m], p] + [f"{a[k]:.{dd}f}" for k, dd in METS])
        L.append(_tabla(["Modelo", "Partición"] + [k for k, _ in METS], filas) + "\n")

    # ---- Experimento del rezago ----
    f = res / "experimento_rezago.csv"
    if f.exists():
        d = pd.read_csv(f)
        L.append("## Experimento: rezago anual y colapso fuera de tiempo del MLP\n")
        L.append("Hipótesis: en 2025 el rezago anual (t+h−364) nunca está disponible (falta 2024 en la fuente) y en entrenamiento solo "
                 "faltaba en 2021 (demanda baja), así que la bandera de disponibilidad puede actuar como \"estamos en 2021\". "
                 f"MLP con la config base, {d['semilla'].nunique()} semillas por variante.\n")
        filas, est = [], {}
        for v, g in d.groupby("variante", sort=False):
            est[v] = g
            filas.append([v] + [_ms(g[f"{p}_{k}"], dd) for p in ("prueba", "prueba_fuera_de_tiempo") for k, dd in (("MASE", 3), ("sesgo", 1), ("cobertura_p90", 3))])
        L.append(_tabla(["Variante", "Prueba MASE", "Prueba sesgo", "Prueba cobertura", "Fuera de tiempo MASE", "Fuera de tiempo sesgo",
                         "Fuera de tiempo cobertura"], filas) + "\n")
        if "rezago_si" in est and len(est) > 1:
            a = est["rezago_si"]["prueba_fuera_de_tiempo_MASE"]
            mejoras = {v: float(a.mean() - g["prueba_fuera_de_tiempo_MASE"].mean()) for v, g in est.items() if v != "rezago_si"}
            ok = [v for v, mj in mejoras.items() if mj > a.std(ddof=1)]
            txt = ("; ".join(f"{v}: MASE fuera de tiempo {est[v]['prueba_fuera_de_tiempo_MASE'].mean():.3f} frente a {a.mean():.3f} con rezago "
                             f"(diferencia {mj:+.3f})" for v, mj in mejoras.items()))
            L.append(f"Criterio: la hipótesis se considera respaldada si una variante baja el MASE fuera de tiempo medio en más de una "
                     f"desviación estándar de la variante con rezago ({a.std(ddof=1):.3f}). Resultado: {txt}. "
                     + ("**Respaldada** por " + ", ".join(ok) + "." if ok else "**No respaldada**: ninguna variante supera ese umbral.") + "\n")

    # ---- Ablación de la pérdida ----
    f = res / "ablacion_perdida.csv"
    if f.exists():
        d = pd.read_csv(f)
        L.append("## Ablación de la pérdida (MLP con su mejor config)\n")
        filas = [[v, len(g)] + [_ms(g[f"prueba_{k}"], dd) for k, dd in METS] for v, g in d.groupby("perdida_puntual", sort=False)]
        L.append(_tabla(["Pérdida puntual", "Semillas"] + [f"Prueba {k}" for k, _ in METS], filas))
        pm = d.groupby("perdida_puntual")["prueba_MASE"].mean()
        if {"poisson", "mse"} <= set(pm.index):
            L.append(f"\nDiferencia de MASE de prueba (mse − poisson) = {pm['mse'] - pm['poisson']:+.3f} "
                     f"(desv. est. por semilla: poisson {d[d.perdida_puntual == 'poisson']['prueba_MASE'].std(ddof=1):.3f}, "
                     f"mse {d[d.perdida_puntual == 'mse']['prueba_MASE'].std(ddof=1):.3f}).\n")

    # ---- Búsqueda ----
    if pres:
        L.append("## Presupuesto de la búsqueda\n")
        L.append(_tabla(["Familia", "Configuraciones", "Tiempo de pared (s)", "Tiempo de CPU sumado (s)", "Mejor MASE de validación"],
                        [[NOMBRE[m], v["n_configuraciones"], v["tiempo_pared_s"], v["tiempo_cpu_total_s"], f"{v['mejor_mase_validacion']:.4f}"]
                         for m, v in pres.items()]) + "\n")

    # ---- Enmascarados ----
    try:
        datos = dm.cargar_datos(cfg)
        r = dm.resumen_enmascarados(datos)
        L.append("## Días enmascarados por anomalía (objetivos no válidos)\n")
        L.append(f"Banderas: {', '.join(cfg['muestras']['enmascarar_anomalias'])}. Días con despachos normales y más de 50 % de ellos "
                 "con cero pasajeros se interpretan como falla de reporte (p. ej. Villavicencio → Bogotá, 14-28 de marzo de 2022), no como demanda.\n")
        pv = r.pivot(index="ruta", columns="particion", values="dias_enmascarados")
        L.append(_tabla(["Ruta"] + list(pv.columns), [[i] + list(map(int, row)) for i, row in pv.iterrows()]) + "\n")
    except Exception as e:  # noqa: BLE001
        L.append(f"(No se pudo calcular el resumen de días enmascarados: {e})\n")
    destino = res / "comparacion_modelos.md"
    destino.write_text("\n".join(L), encoding="utf-8")
    return destino


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    configuracion.agregar_argumentos(ap, "modulo1_demanda/configs/modelos.yaml")
    a = ap.parse_args(argv)
    ruta = Path(a.config)
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    print("Escrito", construir(cfg))


if __name__ == "__main__":
    main()
