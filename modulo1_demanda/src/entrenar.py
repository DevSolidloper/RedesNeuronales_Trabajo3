"""Entrena (si aplica) y evalúa un modelo de pronóstico a 30 días en validación, prueba y prueba fuera de tiempo.

Uso:
  python modulo1_demanda/src/entrenar.py --modelo mlp
  python modulo1_demanda/src/entrenar.py --modelo rnn --set rnn.celda=lstm --set entrenamiento.lr=0.0005 --etiqueta lstm1

Salidas (etiqueta = --etiqueta o `etiqueta` de la config):
  models/<modelo>_<etiqueta>.pt y .json        modelo + config, escalas s_r, nº de parámetros, época elegida y tiempos
  resultados/predicciones_<modelo>_<etiqueta>.csv   ruta, origen, h, fecha, y, yhat, q90, particion, valido
  resultados/metricas_<modelo>_<etiqueta>.json
  resultados/historia_<modelo>_<etiqueta>.json      (redes) pérdidas por época y época elegida
La prueba fuera de tiempo NO reentrena: usa el modelo ajustado con entrenamiento (y validación para elegir/calibrar).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import comun  # noqa: E402
import datos_modelo as dm  # noqa: E402
import metricas as met  # noqa: E402
import modelos as mod  # noqa: E402
from common import configuracion  # noqa: E402
from common.reproducibilidad import Cronometro, contar_parametros, fijar_semilla  # noqa: E402

MODELOS = ["ingenuo_estacional", "lineal", "ets", "mlp", "rnn"]
EVALUACION = ["validacion", "prueba", "prueba_fuera_de_tiempo"]


def cfg_particiones(particiones):
    """Particiones cuyas muestras hay que construir: entrenamiento más las evaluadas."""
    return ["entrenamiento"] + [p for p in particiones if p != "entrenamiento"]


def _predicciones_df(datos, m, yhat, q, particion):
    n, H = yhat.shape
    origen = datos.fechas[m.origen]
    h = np.arange(1, H + 1)
    fecha = datos.fechas.to_numpy()[m.origen[:, None] + h[None, :]]
    return pd.DataFrame({
        "ruta": np.repeat(np.array(datos.rutas)[m.ruta], H),
        "origen": np.repeat(origen.to_numpy(), H),
        "h": np.tile(h, n),
        "fecha": fecha.ravel(),
        "y": np.where(m.mask, m.y, np.nan).ravel(),
        "yhat": yhat.ravel(), "q90": q.ravel(), "particion": particion,
        "valido": m.mask.ravel().astype(int)})


def ejecutar(cfg, modelo, etiqueta=None, datos=None, muestras=None, guardar=True, verbose=True, particiones=None, prefijo_log=""):
    """Entrena/evalúa `modelo` con `cfg`. Devuelve dict con métricas, predicciones, tiempos, parámetros e historia.

    particiones: particiones a evaluar (defecto las tres; la validación se incluye siempre porque calibra el cuantil y
    elige alpha). La búsqueda de hiperparámetros evalúa solo validación (no calcula nada sobre la prueba).
    """
    particiones = list(particiones or EVALUACION)
    if "validacion" not in particiones:
        particiones.insert(0, "validacion")
    if modelo not in MODELOS:
        raise ValueError(f"modelo desconocido: {modelo} (opciones: {MODELOS})")
    etiqueta = etiqueta or cfg["etiqueta"]
    torch.set_num_threads(int(cfg["hilos_torch"]))
    fijar_semilla(cfg["semilla"])
    crono = Cronometro()
    with crono("preparar_datos"):
        datos = datos or dm.cargar_datos(cfg)
        muestras = muestras or dm.todas_las_muestras(datos, cfg_particiones(particiones))
    R, H = len(datos.rutas), int(cfg["muestras"]["horizonte"])
    tau = float(cfg["perdida"]["cuantil"])
    bloques = cfg["muestras"]["bloques_horizonte"]
    tr, va = muestras["entrenamiento"], muestras["validacion"]
    info = {"modelo": modelo, "etiqueta": etiqueta, "n_parametros_entrenables": 0, "epoca_elegida": None}
    historia = None

    # ---- Ajuste y función de predicción (yhat, q90 | None) por partición ----
    q_directo = False
    if modelo == "ingenuo_estacional":
        pred = lambda m, nombre: (mod.predecir_ingenuo(m, cfg), None)  # noqa: E731
    elif modelo == "lineal":
        with crono("entrenamiento"):
            lin = mod.Lineal(cfg["lineal"]["alphas"]).ajustar(tr, va, R)
        info.update(alpha_elegido=lin.alpha, errores_validacion_por_alpha={str(k): v for k, v in lin.errores_val.items()},
                    n_parametros_entrenables=lin.n_parametros)
        pred = lambda m, nombre: (lin.predecir(m, R), None)  # noqa: E731
    elif modelo == "ets":
        info["ets_fallos_o_ingenuo"] = {}

        def pred(m, nombre):
            yh, fallos = mod.predecir_ets(datos, m, cfg)
            info["ets_fallos_o_ingenuo"][nombre] = {"muestras_con_ingenuo": int(fallos), "muestras": len(m)}
            return yh, None
    else:
        q_directo = True
        ttr = mod.a_tensores(tr)
        # Parada temprana: opcionalmente con un subconjunto fijo de orígenes de validación (cada k días); la evaluación
        # final (métricas, calibración) usa siempre todos los orígenes
        k = int(cfg[modelo].get("paso_validacion_epoca", 1))
        sub = (va.origen - va.origen.min()) % k == 0
        tva = {c: v[torch.from_numpy(sub)] for c, v in mod.a_tensores(va).items()}
        red = mod.construir_red(modelo, cfg, ttr, R)
        info["n_parametros_entrenables"] = contar_parametros(red)
        with crono("entrenamiento"):
            historia = mod.entrenar_red(red, ttr, tva, cfg, cfg["semilla"], prefijo_log)
        info["epoca_elegida"] = historia["epoca_elegida"]
        info["epocas_ejecutadas"] = historia["epocas_ejecutadas"]
        pred = lambda m, nombre: mod.predecir_red(red, mod.a_tensores(m))  # noqa: E731

    # ---- Predicciones y cuantil ----
    sal, off = {}, None
    with crono("prediccion"):
        for nombre in particiones:
            sal[nombre] = pred(muestras[nombre], nombre)
        if not q_directo:
            yv = sal["validacion"][0]
            off = mod.calibrar_cuantil(va.y, yv, va.mask, va.ruta, R, bloques, tau)
            for nombre in particiones:
                yh = sal[nombre][0]
                sal[nombre] = (yh, mod.aplicar_cuantil(yh, muestras[nombre].ruta, off, bloques).astype(np.float32))
    if verbose and modelo == "ets":
        print("  ETS (muestras con ingenuo por fallo o poca historia):", info["ets_fallos_o_ingenuo"])

    # ---- Métricas ----
    res = {}
    for nombre in particiones:
        m = muestras[nombre]
        yh, q = sal[nombre]
        res[nombre] = met.metricas_completas(m.y, yh, q, m.mask, m.ruta, m.escala, datos.escala_mase, datos.rutas, bloques, tau)
    tiempos = {k: round(v, 3) for k, v in crono.tiempos.items()}
    info["tiempos_s"] = tiempos
    preds = pd.concat([_predicciones_df(datos, muestras[n], *sal[n], n) for n in particiones], ignore_index=True)

    out = {"info": info, "metricas": res, "predicciones": preds, "historia": historia, "tiempos": tiempos,
           "salidas": sal, "cuantil_offsets": off}
    if guardar:
        _guardar(cfg, datos, modelo, etiqueta, info, res, preds, historia, lin if modelo == "lineal" else None,
                 red if q_directo else None, off, muestras)
    return out


def _guardar(cfg, datos, modelo, etiqueta, info, res, preds, historia, lin, red, off, muestras):
    dmod = comun.RAIZ / cfg["salidas"]["dir_modelos"]
    dres = comun.RAIZ / cfg["salidas"]["dir_resultados"]
    dmod.mkdir(parents=True, exist_ok=True)
    dres.mkdir(parents=True, exist_ok=True)
    base = f"{modelo}_{etiqueta}"
    pesos = {"modelo": modelo, "etiqueta": etiqueta}
    if red is not None:
        pesos["state_dict"] = red.state_dict()
    if lin is not None:
        pesos.update(coefs=torch.from_numpy(lin.coefs), mu=torch.from_numpy(lin.mu), sd=torch.from_numpy(lin.sd), alpha=lin.alpha)
    if off is not None:
        pesos["desfase_cuantil"] = torch.from_numpy(off)
    torch.save(pesos, dmod / f"{base}.pt")
    meta = dict(info)
    meta.update(config=cfg, semilla=cfg["semilla"], rutas=datos.rutas,
                escala_sr=dict(zip(datos.rutas, map(float, datos.escala))),
                escala_mase=dict(zip(datos.rutas, map(float, datos.escala_mase))),
                n_muestras={k: len(v) for k, v in muestras.items()},
                dias_enmascarados_por_anomalia=dm.resumen_enmascarados(datos).to_dict("records"),
                particiones={k: [str(datos.fechas[a].date()), str(datos.fechas[b].date())] for k, (a, b) in datos.particiones.items()})
    comun.guardar_json(meta, dmod / f"{base}.json")
    comun.guardar_json(res, dres / f"metricas_{base}.json")
    preds.to_csv(dres / f"predicciones_{base}.csv", index=False, encoding="utf-8")
    if historia is not None:
        comun.guardar_json(historia, dres / f"historia_{base}.json")


def resumen_texto(res, info):
    """Líneas de texto con las métricas agregadas de cada partición."""
    L = [f"Modelo {info['modelo']} [{info['etiqueta']}]  parámetros entrenables: {info['n_parametros_entrenables']}  "
         f"época elegida: {info['epoca_elegida']}  tiempos(s): {info['tiempos_s']}"]
    for n, r in res.items():
        a = r["agregado"]
        L.append(f"  {n:24s} MAE={a['MAE']:.1f} RMSE={a['RMSE']:.1f} MASE={a['MASE']:.3f} cob90={a['cobertura_p90']:.3f} "
                 f"pinball={a['pinball']:.1f} pinball_esc={a['pinball_escalado']:.4f} (n={a['n']})")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, choices=MODELOS)
    ap.add_argument("--etiqueta", default=None, help="sufijo de los archivos de salida (defecto: etiqueta de la config)")
    configuracion.agregar_argumentos(ap, "modulo1_demanda/configs/modelos.yaml")
    a = ap.parse_args(argv)
    ruta = Path(a.config)
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    out = ejecutar(cfg, a.modelo, a.etiqueta)
    print(resumen_texto(out["metricas"], out["info"]))
    if out["historia"]:
        print(f"  época elegida {out['historia']['epoca_elegida']} de {out['historia']['epocas_ejecutadas']} ejecutadas")


if __name__ == "__main__":
    main()
