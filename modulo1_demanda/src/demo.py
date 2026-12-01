"""Corrida de demostración (< 2 minutos en CPU): ingenuo, lineal y un MLP pequeño con pocas épocas.

Imprime una tabla comparativa en la partición de prueba y guarda una figura de pronóstico vs. real con banda P90 para una
ruta. Los parámetros de la demo están en `demo` de configs/modelos.yaml (las claves de `demo.sobreescribir` reemplazan
las de la config solo aquí); también se aceptan --config y --set para cambiar cualquier parámetro en vivo.

Uso: python modulo1_demanda/src/demo.py [--set demo.ruta_figura=50001-11001] [--set entrenamiento.epocas_max=10]
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import comun  # noqa: E402
import datos_modelo as dm  # noqa: E402
import entrenar  # noqa: E402
from common import configuracion  # noqa: E402


def figura(cfg, datos, muestras, resultados, ruta_png):
    cd = cfg["demo"]
    ri = datos.rutas.index(cd["ruta_figura"])
    m = muestras["prueba"]
    objetivo = pd.Timestamp(cd["fecha_origen_figura"])
    fechas_origen = datos.fechas[m.origen]
    # índice de la muestra de la ruta elegida más cercana a la fecha pedida
    cand = np.nonzero(m.ruta == ri)[0]
    i = cand[int(np.argmin(np.abs((fechas_origen[cand] - objetivo).days)))]
    t, H = int(m.origen[i]), int(cfg["muestras"]["horizonte"])
    dh = int(cd["dias_historia_figura"])
    f_hist = datos.fechas[t - dh + 1:t + 1]
    f_fut = datos.fechas[t + 1:t + H + 1]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(f_hist, datos.y_obs[ri, t - dh + 1:t + 1], color="gray", label="historia (real)")
    ax.plot(f_fut, np.where(m.mask[i], m.y[i], np.nan), color="k", lw=2, label="real")
    nombres = list(resultados)
    principal = nombres[-1]
    colores = plt.cm.tab10(np.arange(len(nombres)))
    for c, nom in zip(colores, nombres):
        yh, q = resultados[nom]["salidas"]["prueba"]
        ax.plot(f_fut, yh[i], color=c, lw=1.5, label=f"{nom} (ŷ)")
        if nom == principal:
            ax.fill_between(f_fut, yh[i], q[i], color=c, alpha=0.25, label=f"{nom}: banda hasta q90")
    ax.axvline(datos.fechas[t], color="red", ls=":", lw=1)
    ax.set_title(f"Ruta {cd['ruta_figura']} - origen {datos.fechas[t].date()} - pronóstico a {H} días "
                 f"(banda: entre la media y el cuantil 90 %)")
    ax.set_ylabel("pasajeros por día")
    ax.legend(fontsize=8, ncol=2)
    fig.autofmt_xdate()
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    configuracion.agregar_argumentos(ap, "modulo1_demanda/configs/modelos.yaml")
    a = ap.parse_args(argv)
    ruta = Path(a.config)
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    cd = cfg["demo"]
    cfg = configuracion.aplicar_sets(cfg, [f"{k}={v}" for k, v in cd["sobreescribir"].items()])
    t0 = time.perf_counter()
    datos = dm.cargar_datos(cfg)
    muestras = dm.todas_las_muestras(datos)
    resultados = {}
    for nombre in cd["modelos"]:
        print(f"-> {nombre} ...", flush=True)
        resultados[nombre] = entrenar.ejecutar(cfg, nombre, cd["etiqueta"], datos, muestras, verbose=False)
    png = comun.RAIZ / cfg["salidas"]["dir_figuras"] / "m1_demo_pronostico.png"
    figura(cfg, datos, muestras, resultados, png)

    print("\nTabla comparativa (partición de prueba; q90: empírico en validación para ingenuo/lineal, de la red para el MLP)")
    filas = []
    for nombre, r in resultados.items():
        ag = r["metricas"]["prueba"]["agregado"]
        filas.append({"modelo": nombre, "MAE": ag["MAE"], "RMSE": ag["RMSE"], "MASE": ag["MASE"],
                      "cobertura_p90": ag["cobertura_p90"], "pinball": ag["pinball"],
                      "parametros": r["info"]["n_parametros_entrenables"],
                      "t_entrenamiento_s": r["tiempos"].get("entrenamiento", 0.0)})
    print(pd.DataFrame(filas).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nFigura: {png}\nTiempo total de la demo: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
