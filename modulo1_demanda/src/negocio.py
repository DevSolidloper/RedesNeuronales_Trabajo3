"""Preguntas de negocio del Módulo 1: flota, conductores, valor del pronóstico, temporada alta y sensibilidad.

Usa las predicciones guardadas (resultados/predicciones_<modelo>_final.csv) y configs/operacion.yaml; no reentrena.
Salidas: resultados/negocio.md, resultados/negocio.json, resultados/dimensionamiento_30dias.csv,
resultados/pronostico_app.csv y las figuras m1_flota_conductores, m1_sensibilidad_flota y m1_valor_pronostico.

Uso: python modulo1_demanda/src/negocio.py [--set ocupacion_objetivo=0.9 --set planeacion.cuantil=puntual ...]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import comun
import operacion as op
from common import configuracion

REDES, REFERENCIAS = ["mlp", "rnn"], ["ingenuo_estacional", "lineal", "ets"]


def tabla_md(df):
    """DataFrame -> tabla Markdown (sin dependencias extra)."""
    def f(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:,.2f}".rstrip("0").rstrip(".") if np.isfinite(v) else "∞"
        return str(v)
    cab = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([cab, sep] + ["| " + " | ".join(f(v) for v in fila) + " |" for fila in df.itertuples(index=False)])


def _mase_val(res, modelo, etiqueta):
    f = res / f"metricas_{modelo}_{etiqueta}.json"
    return comun.leer_json(f)["validacion"]["agregado"]["MASE"] if f.exists() else np.inf


def elegir(res, candidatos, pedido, etiqueta):
    """Modelo pedido o, con 'auto', el de menor MASE de validación (nunca se mira la prueba para elegir)."""
    if pedido != "auto":
        return pedido
    return min(candidatos, key=lambda m: _mase_val(res, m, etiqueta))


def cargar(cfg):
    cfg_d = comun.cargar_config(comun.RAIZ / cfg["rutas"]["config_datos"])
    proc, res, fig = (comun.dir_salida(cfg_d, k) for k in ("dir_processed", "dir_resultados", "dir_figuras"))
    rutas = pd.read_csv(proc / "m1_rutas_seleccionadas.csv")
    detalle = pd.read_csv(proc / "m1_diario_detalle.csv")
    series = pd.read_csv(proc / "m1_series_diarias.csv", usecols=["ruta_id", "nombre_origen", "nombre_destino"]).drop_duplicates("ruta_id")
    nombres = {r.ruta_id: f"{r.nombre_origen.split(',')[0].title()} → {r.nombre_destino.split(',')[0].title()}" for r in series.itertuples()}
    return cfg_d, proc, res, fig, rutas, detalle, nombres


def leer_pred(res, modelo, etiqueta):
    return pd.read_csv(res / f"predicciones_{modelo}_{etiqueta}.csv")


def plan_par(tabla, par, p, columna):
    """Dimensiona un par con la columna de demanda indicada ('yhat', 'q90' o 'y'). Devuelve la tabla con las columnas nuevas."""
    t = tabla[tabla["par_id"] == par].copy()
    d = op.dimensionar(t[f"{columna}_ida"], t[f"{columna}_vuelta"], p)
    for k, v in d.items():
        t[k] = v
    return t


def nombre_par(par, ida, nombres):
    return nombres[ida].replace(" → ", " ↔ ")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    configuracion.agregar_argumentos(ap, "modulo1_demanda/configs/operacion.yaml")
    a = ap.parse_args(argv)
    ruta = Path(a.config)
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    cfg_d, proc, res, fig, rutas, detalle, nombres = cargar(cfg)
    et = cfg["planeacion"]["etiqueta"]
    red = elegir(res, REDES, cfg["planeacion"]["red"], et)
    ref = elegir(res, REFERENCIAS, cfg["planeacion"]["referencia"], et)
    col = "q90" if cfg["planeacion"]["cuantil"] == "q90" else "yhat"
    cap = op.capacidad_por_ruta(detalle, cfg["capacidad_por_clase"])
    lista = op.pares(rutas)
    P = {par: op.parametros_par(cfg, par, ida, vuelta, cap) for par, ida, vuelta in lista}
    pred = {m: leer_pred(res, m, et) for m in (red, ref)}
    ancho = {m: op.tabla_pares(pred[m], rutas) for m in (red, ref)}
    md, js = [], {"red": red, "referencia": ref, "cuantil_planeacion": col}
    md += ["# Módulo 1 — Preguntas de negocio", "",
           f"Red usada: **{red}**; modelo de referencia: **{ref}** (ambos elegidos por MASE de validación). "
           f"Se dimensiona con **{'el cuantil 0,90' if col == 'q90' else 'el pronóstico puntual'}**. "
           "Los parámetros operativos están en `configs/operacion.yaml` y son supuestos salvo donde se cita una norma.", ""]

    # ---------------------------------------------------------------- parámetros por par
    filas = []
    for par, ida, vuelta in lista:
        p = P[par]
        filas.append({"par": nombre_par(par, ida, nombres), "sillas por despacho (ida)": round(p["cap_ida"], 1),
                      "sillas por despacho (vuelta)": round(p["cap_vuelta"], 1), "horas por trayecto": p["t_trayecto"],
                      "vueltas por vehículo y día": p["vueltas"], "conductores por vehículo en ruta": p["tripulacion"]})
    md += ["## Parámetros por par de municipios", "", tabla_md(pd.DataFrame(filas)), ""]

    # ---------------------------------------------------------------- 1 y 2: flota y conductores, últimos 30 días pronosticados
    ult = ancho[red]["origen"].max()
    plan = pd.concat([plan_par(ancho[red][ancho[red]["origen"] == ult], par, P[par], col) for par, _, _ in lista])
    plan["par"] = plan["par_id"].map({par: nombre_par(par, ida, nombres) for par, ida, _ in lista})
    plan.to_csv(res / "dimensionamiento_30dias.csv", index=False, encoding="utf-8")
    resumen = plan.groupby("par").agg(despachos_dia=("despachos_ida", lambda s: 0), vehiculos_medio=("vehiculos", "mean"),
                                      vehiculos_max=("vehiculos", "max"), conductores_medio=("conductores", "mean"),
                                      conductores_max=("conductores", "max"))
    resumen["despachos_dia"] = plan.assign(d=plan["despachos_ida"] + plan["despachos_vuelta"]).groupby("par")["d"].mean()
    resumen = resumen.round(1).reset_index()
    md += [f"## 1 y 2. Flota y conductores para los 30 días pronosticados desde {ult}", "",
           "Fórmulas (por par y día; s = ida, vuelta):", "",
           "- despachos_s = ⌈ demanda_s / (capacidad_s × ocupación objetivo) ⌉",
           "- vueltas = ⌊ horas de operación / (2 × (tiempo de viaje + tiempo en terminal)) ⌋",
           "- vehículos = ⌈ máx(despachos_ida, despachos_vuelta) / vueltas ⌉",
           "- conductores = ⌈ (despachos_ida + despachos_vuelta) × horas por trayecto / jornada diaria × (días de operación × jornada diaria / jornada semanal) / (1 − ausentismo) ⌉", "",
           tabla_md(resumen), ""]
    js["plan_30_dias"] = {"origen": ult, "resumen": resumen.to_dict("records")}

    figura, ejes = plt.subplots(len(lista), 1, figsize=(10, 2.3 * len(lista)), sharex=True)
    for ax, (par, ida, _) in zip(ejes, lista):
        t = plan[plan["par_id"] == par]
        f = pd.to_datetime(t["fecha"])
        ax.step(f, t["vehiculos"], where="mid", label="vehículos", color="#1f77b4")
        ax.step(f, t["conductores"], where="mid", label="conductores", color="#d62728")
        ax.set_title(nombre_par(par, ida, nombres), fontsize=9, loc="left")
        ax.grid(alpha=0.3)
    ejes[0].legend(ncol=2, fontsize=8, loc="upper right")
    figura.suptitle(f"Flota y conductores requeridos por día (pronóstico {col} de {red}, origen {ult})", fontsize=10)
    figura.autofmt_xdate()
    figura.tight_layout()
    figura.savefig(fig / "m1_flota_conductores.png", dpi=130)
    plt.close(figura)

    # archivo liviano para la app: último pronóstico de la red y de la referencia por ruta
    app = pred[red][pred[red]["origen"] == ult][["ruta", "origen", "h", "fecha", "y", "yhat", "q90"]].merge(
        pred[ref][pred[ref]["origen"] == ult][["ruta", "fecha", "yhat", "q90"]], on=["ruta", "fecha"], suffixes=("", "_ref"))
    app["modelo_red"], app["modelo_ref"] = red, ref
    app["nombre"] = app["ruta"].map(nombres)
    app.to_csv(res / "pronostico_app.csv", index=False, encoding="utf-8")

    # ---------------------------------------------------------------- sensibilidad
    v = float(cfg["sensibilidad"]["variacion"])
    base_t = ancho[red][ancho[red]["origen"] == ult]

    def veh_dia(mult=None, f_dem=1.0):
        tot = 0.0
        for par, ida, vuelta in lista:
            p = op.parametros_par(cfg, par, ida, vuelta, cap, mult)
            t = base_t[base_t["par_id"] == par]
            tot += op.dimensionar(t[f"{col}_ida"] * f_dem, t[f"{col}_vuelta"] * f_dem, p)["vehiculos"].sum()
        return tot

    v0 = veh_dia()
    sens = [{"factor": "demanda", "menos": veh_dia(f_dem=1 - v), "mas": veh_dia(f_dem=1 + v)}]
    for k in ("capacidad", "ocupacion", "horas_operacion", "tiempo_viaje"):
        sens.append({"factor": k, "menos": veh_dia({k: 1 - v}), "mas": veh_dia({k: 1 + v})})
    sens = pd.DataFrame(sens)
    sens["cambio_menos_%"] = (100 * (sens["menos"] / v0 - 1)).round(1)
    sens["cambio_mas_%"] = (100 * (sens["mas"] / v0 - 1)).round(1)
    sens["amplitud_%"] = (sens["cambio_mas_%"] - sens["cambio_menos_%"]).abs()
    influyente = sens[sens["factor"] != "demanda"].sort_values("amplitud_%", ascending=False).iloc[0]["factor"]
    md += [f"## Sensibilidad de la flota (vehículos-día en los 30 días; base = {v0:.0f})", "",
           f"Cada factor se mueve ±{100 * v:.0f} %. El parámetro operativo más influyente es **{influyente}**.", "",
           tabla_md(sens[["factor", "cambio_menos_%", "cambio_mas_%", "amplitud_%"]]), ""]
    js["sensibilidad"] = {"vehiculos_dia_base": v0, "tabla": sens.to_dict("records"), "parametro_mas_influyente": influyente}
    s2 = sens.sort_values("amplitud_%")
    figura, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.barh(s2["factor"], s2["cambio_mas_%"], color="#d62728", label=f"+{100 * v:.0f} %")
    ax.barh(s2["factor"], s2["cambio_menos_%"], color="#1f77b4", label=f"−{100 * v:.0f} %")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Cambio en los vehículos-día requeridos (%)")
    ax.set_title("Sensibilidad de la flota a la demanda y a los parámetros operativos", fontsize=10)
    ax.legend(fontsize=8)
    figura.tight_layout()
    figura.savefig(fig / "m1_sensibilidad_flota.png", dpi=130)
    plt.close(figura)

    # ---------------------------------------------------------------- 3: valor del pronóstico en la prueba
    filas = []
    for m in (red, ref):
        t = ancho[m]
        t = t[(pred[m].drop_duplicates(["origen"]).set_index("origen")["particion"].reindex(t["origen"]).to_numpy() == "prueba")]
        t = t[(t["valido_ida"] == 1) & (t["valido_vuelta"] == 1)].dropna(subset=["y_ida", "y_vuelta"])
        n_planes = t["origen"].nunique()
        for c in ("yhat", "q90"):
            sin, sobra, falta, dem = 0.0, 0.0, 0.0, 0.0
            for par, _, _ in lista:
                x = t[t["par_id"] == par]
                pl = op.dimensionar(x[f"{c}_ida"], x[f"{c}_vuelta"], P[par])
                re = op.dimensionar(x["y_ida"], x["y_vuelta"], P[par])
                sin += np.maximum(0, x["y_ida"] - pl["despachos_ida"] * P[par]["cap_ida"]).sum()
                sin += np.maximum(0, x["y_vuelta"] - pl["despachos_vuelta"] * P[par]["cap_vuelta"]).sum()
                sobra += np.maximum(0, pl["vehiculos"] - re["vehiculos"]).sum()
                falta += np.maximum(0, re["vehiculos"] - pl["vehiculos"]).sum()
                dem += x["y_ida"].sum() + x["y_vuelta"].sum()
            filas.append({"modelo": m, "dimensionado con": "puntual" if c == "yhat" else "P90", "planes": n_planes,
                          "pasajeros sin atender por plan": sin / n_planes, "% de la demanda sin atender": 100 * sin / dem,
                          "vehículos-día sobrantes por plan": sobra / n_planes, "vehículos-día faltantes por plan": falta / n_planes})
    valor = pd.DataFrame(filas)
    c_p, c_v = float(cfg["costos"]["pasajero_sin_atender"]), float(cfg["costos"]["vehiculo_dia_sobrante"])
    valor["costo por plan (millones)"] = (c_p * valor["pasajeros sin atender por plan"] + c_v * valor["vehículos-día sobrantes por plan"]) / 1e6
    md += ["## 3. Valor del pronóstico en el periodo de prueba", "",
           "Un «plan» es un pronóstico a 30 días desde un origen; se promedian todos los orígenes de la prueba. Un pasajero queda sin "
           "atender cuando la demanda real supera las sillas despachadas (capacidad completa, sin la holgura de la ocupación objetivo).", "",
           tabla_md(valor.round(2)), ""]
    eq = []
    for m in (red, ref):
        a_, b_ = valor[(valor["modelo"] == m) & (valor["dimensionado con"] == "puntual")].iloc[0], valor[(valor["modelo"] == m) & (valor["dimensionado con"] == "P90")].iloc[0]
        d_sin, d_sob = a_["pasajeros sin atender por plan"] - b_["pasajeros sin atender por plan"], b_["vehículos-día sobrantes por plan"] - a_["vehículos-día sobrantes por plan"]
        eq.append({"modelo": m, "pasajeros evitados por vehículo-día extra": d_sin / d_sob if d_sob > 0 else np.inf})
    eq = pd.DataFrame(eq)
    md += ["Regla de decisión: conviene dimensionar con el P90 cuando un vehículo-día ocioso cuesta menos que esta cantidad de pasajeros perdidos:", "",
           tabla_md(eq.round(1)), "",
           f"Con los costos supuestos ({c_p:,.0f} por pasajero sin atender y {c_v:,.0f} por vehículo-día sobrante) la relación es de "
           f"{c_v / c_p:.1f} pasajeros por vehículo-día.", ""]
    js["valor_pronostico"] = {"tabla": valor.to_dict("records"), "equilibrio": eq.to_dict("records")}
    razones = np.logspace(-0.5, 2.5, 60)       # costo de un vehículo-día sobrante medido en pasajeros perdidos
    figura, ax = plt.subplots(figsize=(8, 4))
    for _, r in valor.iterrows():
        ax.plot(razones, r["pasajeros sin atender por plan"] + razones * r["vehículos-día sobrantes por plan"],
                label=f"{r['modelo']} · {r['dimensionado con']}", ls="-" if r["modelo"] == red else "--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Costo de un vehículo-día sobrante, en pasajeros sin atender equivalentes")
    ax.set_ylabel("Costo por plan (pasajeros equivalentes)")
    ax.set_title("Costo operativo según el costo relativo de sobrar frente a quedarse corto (prueba)", fontsize=10)
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    figura.tight_layout()
    figura.savefig(fig / "m1_valor_pronostico.png", dpi=130)
    plt.close(figura)

    # ---------------------------------------------------------------- 4: temporada alta
    ta = cfg["temporada_alta"]

    def ventana(ini, fin):
        # origen más reciente anterior a la ventana cuyo horizonte de 30 días la cubre completa
        t = ancho[red]
        cubre = t[t["fecha"] == fin]["origen"]
        org = cubre[cubre < ini].max()
        t = t[(t["origen"] == org) & (t["fecha"] >= ini) & (t["fecha"] <= fin)]
        return pd.concat([plan_par(t, par, P[par], col) for par, _, _ in lista]), org

    alta, org_a = ventana(ta["inicio"], ta["fin"])
    normal, org_n = ventana(ta["semana_normal_inicio"], ta["semana_normal_fin"])
    filas = []
    for par, ida, _ in lista:
        A, N = alta[alta["par_id"] == par], normal[normal["par_id"] == par]
        real = op.dimensionar(A["y_ida"], A["y_vuelta"], P[par])["vehiculos"]      # lo que habría exigido la demanda real
        filas.append({"par": nombre_par(par, ida, nombres), "vehículos semana normal (máx.)": N["vehiculos"].max(),
                      "vehículos temporada alta (máx.)": A["vehiculos"].max(), "vehículos adicionales": A["vehiculos"].max() - N["vehiculos"].max(),
                      "vehículos con la demanda real en alta (máx.)": float(np.nanmax(real)),
                      "conductores semana normal (máx.)": N["conductores"].max(), "conductores temporada alta (máx.)": A["conductores"].max(),
                      "conductores adicionales": A["conductores"].max() - N["conductores"].max(),
                      "días de alta sobre el máximo normal": int((A["vehiculos"] > N["vehiculos"].max()).sum())})
    alta_t = pd.DataFrame(filas)
    md += [f"## 4. Temporada alta ({ta['inicio']} a {ta['fin']}) frente a una semana normal ({ta['semana_normal_inicio']} a {ta['semana_normal_fin']})", "",
           f"Planeado con el {col} de {red} desde el origen más reciente que cubre cada ventana completa ({org_n} para la semana normal y {org_a} para la temporada alta).", "",
           tabla_md(alta_t), ""]
    js["temporada_alta"] = alta_t.to_dict("records")

    (res / "negocio.md").write_text("\n".join(md), encoding="utf-8")
    comun.guardar_json(js, res / "negocio.json")
    print("\n".join(md))


if __name__ == "__main__":
    main()
