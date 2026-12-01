"""Experimento completo del Módulo 1 con un solo comando: base -> rezago -> búsqueda -> finales -> semillas -> ablación -> figuras.

Pasos (se pueden elegir con --pasos):
  base       los 5 modelos con la config por defecto (etiqueta base)
  rezago     experimento del rezago anual (MLP base, variantes x semillas)
  busqueda   búsqueda de hiperparámetros por familia -> configs/mejor_<modelo>.yaml
  finales    ingenuo, Ridge y ETS con su mejor config (etiqueta final; son deterministas: una corrida)
  semillas   mlp y rnn con la mejor config y 30 semillas -> models/<modelo>_final.*
  ablacion   pérdida poisson vs mse con la mejor config de mlp
  figuras    figuras en figures/ y resultados/comparacion_modelos.md

Uso: python modulo1_demanda/src/experimento.py [--modelos mlp rnn lineal ets ingenuo_estacional] [--pasos base busqueda ...]
                                              [--set clave=valor ...]
"""
import argparse
import time
from pathlib import Path

import comun
import datos_modelo as dm
import entrenar
from common import configuracion

PASOS = ["base", "rezago", "busqueda", "finales", "semillas", "ablacion", "figuras"]
TODOS = ["ingenuo_estacional", "lineal", "ets", "mlp", "rnn"]


def _cfg_mejor(modelo, sets):
    ruta = comun.RAIZ / "modulo1_demanda" / "configs" / f"mejor_{modelo}.yaml"
    return configuracion.cargar_con_sets(ruta, sets)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", nargs="+", default=TODOS, choices=TODOS)
    ap.add_argument("--pasos", nargs="+", default=PASOS, choices=PASOS)
    ap.add_argument("--acumular", action="store_true", help="suma los tiempos a resultados/tiempo_experimento.json existente (corridas por partes)")
    configuracion.agregar_argumentos(ap, "modulo1_demanda/configs/modelos.yaml")
    a = ap.parse_args(argv)
    ruta = Path(a.config)
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    t_total = time.perf_counter()
    tiempos = {}
    res = comun.RAIZ / cfg["salidas"]["dir_resultados"]
    res.mkdir(parents=True, exist_ok=True)

    def paso(nombre):
        print(f"\n===== {nombre} =====", flush=True)
        return time.perf_counter()

    datos = dm.cargar_datos(cfg)
    dm.resumen_enmascarados(datos).to_csv(res / "enmascarados_anomalias.csv", index=False, encoding="utf-8")

    if "base" in a.pasos:
        t0 = paso("modelos base")
        muestras = dm.todas_las_muestras(datos)
        for m in a.modelos:
            out = entrenar.ejecutar(cfg, m, "base", datos, muestras, verbose=False)
            print(entrenar.resumen_texto(out["metricas"], out["info"]), flush=True)
        tiempos["base"] = time.perf_counter() - t0

    if "rezago" in a.pasos and "mlp" in a.modelos:
        import ablaciones
        t0 = paso("experimento del rezago anual")
        d = ablaciones.experimento_rezago(cfg)
        print(d.groupby("variante", sort=False)[["prueba_MASE", "prueba_sesgo", "prueba_fuera_de_tiempo_MASE",
                                                 "prueba_fuera_de_tiempo_sesgo"]].mean().to_string())
        tiempos["rezago"] = time.perf_counter() - t0

    if "busqueda" in a.pasos:
        import buscar
        for m in [x for x in a.modelos if x in buscar.FAMILIAS]:
            t0 = paso(f"búsqueda {m}")
            df, mejor, pres = buscar.buscar(cfg, m)
            buscar.guardar_busqueda(cfg, m, df, mejor, pres)
            print(f"  mejor configuración {pres['mejor_configuracion']}: MASE validación {pres['mejor_mase_validacion']:.4f}; "
                  f"{pres['n_configuraciones']} configuraciones en {pres['tiempo_pared_s']} s", flush=True)
            tiempos[f"busqueda_{m}"] = time.perf_counter() - t0

    if "finales" in a.pasos:
        t0 = paso("líneas base con su mejor config (modelos deterministas: una corrida)")
        for m in [x for x in a.modelos if x in ("ingenuo_estacional", "lineal", "ets")]:
            c = cfg if m == "ingenuo_estacional" else _cfg_mejor(m, a.sets)
            out = entrenar.ejecutar(c, m, "final", verbose=False)
            print(entrenar.resumen_texto(out["metricas"], out["info"]), flush=True)
        tiempos["finales"] = time.perf_counter() - t0

    if "semillas" in a.pasos:
        import semillas
        for m in [x for x in a.modelos if x in ("mlp", "rnn")]:
            t0 = paso(f"semillas {m}")
            semillas.ejecutar_semillas(_cfg_mejor(m, a.sets), m)
            tiempos[f"semillas_{m}"] = time.perf_counter() - t0

    if "ablacion" in a.pasos and "mlp" in a.modelos:
        import ablaciones
        t0 = paso("ablación de la pérdida")
        d = ablaciones.ablacion_perdida(_cfg_mejor("mlp", a.sets))
        print(d.groupby("perdida_puntual")[["prueba_MAE", "prueba_MASE", "prueba_pinball", "prueba_cobertura_p90"]].mean().to_string())
        tiempos["ablacion"] = time.perf_counter() - t0

    if "figuras" in a.pasos:
        import figuras
        import reporte
        t0 = paso("figuras y reporte")
        for f in figuras.generar_todas(cfg):
            print("  figura:", f)
        print("  reporte:", reporte.construir(cfg))
        tiempos["figuras"] = time.perf_counter() - t0

    total = time.perf_counter() - t_total
    previo = comun.leer_json(res / "tiempo_experimento.json") if a.acumular and (res / "tiempo_experimento.json").exists() else {}
    pasos_s = {**previo.get("pasos_s", {}), **{k: round(v, 1) for k, v in tiempos.items()}}
    comun.guardar_json({"pasos_s": pasos_s, "total_s": round(previo.get("total_s", 0.0) + total, 1),
                        "modelos": a.modelos, "pasos": a.pasos}, res / "tiempo_experimento.json")
    print(f"\nTiempo total del experimento: {total:.0f} s ({total / 60:.1f} min)")


if __name__ == "__main__":
    main()
