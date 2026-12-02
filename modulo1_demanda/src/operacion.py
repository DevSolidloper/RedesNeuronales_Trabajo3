"""Modelo de dimensionamiento de flota y conductores del Módulo 1 (funciones puras, usadas por negocio.py y por la app).

Para un par de municipios (ida y vuelta) y un día d:
  despachos_s(d) = ceil( demanda_s(d) / (capacidad_s * ocupacion) )        s = ida, vuelta
  vueltas        = max(1, floor( horas_operacion / (2 * (t_viaje + t_terminal)) ))   ciclos completos por vehículo y día
  vehiculos(d)   = ceil( max(despachos_ida, despachos_vuelta) / vueltas )
  conductores(d) = ceil( (despachos_ida + despachos_vuelta) * (t_viaje + t_terminal) / jornada_diaria
                         * (dias_operacion * jornada_diaria / jornada_semanal) / (1 - ausentismo) ) * tripulacion
Cada ciclo de un vehículo atiende un despacho en cada sentido; por eso manda el sentido con más despachos.
"""
import numpy as np
import pandas as pd


def capacidad_por_ruta(detalle, cap_clase):
    """Capacidad media de un despacho por ruta: promedio de las sillas por clase ponderado por los despachos observados."""
    d = detalle[detalle["tipo_despacho"] == "ORIGEN"].copy()
    d["ruta"] = d["origen"].astype(str) + "-" + d["destino"].astype(str)
    d["sillas"] = d["clase_vehiculo"].map(cap_clase)
    d = d.dropna(subset=["sillas"])
    g = d.assign(w=d["sillas"] * d["despachos"]).groupby("ruta")[["w", "despachos"]].sum()
    return (g["w"] / g["despachos"]).to_dict()


def parametros_par(cfg, par_id, ruta_ida, ruta_vuelta, cap_ruta, mult=None):
    """Parámetros de un par. `mult` multiplica capacidad, ocupacion, horas_operacion o tiempo_viaje (sensibilidad)."""
    m = {"capacidad": 1.0, "ocupacion": 1.0, "horas_operacion": 1.0, "tiempo_viaje": 1.0, **(mult or {})}
    c = cfg["conductores"]
    t_viaje = float(cfg["tiempo_viaje_h"][par_id]) * m["tiempo_viaje"]
    t_tray = t_viaje + float(cfg["tiempo_terminal_h"])
    horas = float(cfg["horas_operacion"]) * m["horas_operacion"]
    return {
        "cap_ida": cap_ruta[ruta_ida] * m["capacidad"], "cap_vuelta": cap_ruta[ruta_vuelta] * m["capacidad"],
        "ocupacion": min(1.0, float(cfg["ocupacion_objetivo"]) * m["ocupacion"]),
        "t_trayecto": t_tray, "vueltas": max(1, int(np.floor(horas / (2 * t_tray)))),
        "jornada_diaria": float(c["jornada_diaria_h"]), "jornada_semanal": float(c["jornada_semanal_h"]),
        "dias_operacion": float(c["dias_operacion_semana"]), "ausentismo": float(c["ausentismo"]),
        "tripulacion": 2 if t_viaje > float(c["horas_segundo_conductor"]) else 1,
    }


def dimensionar(dem_ida, dem_vuelta, p):
    """Despachos, vehículos y conductores por día para un par. Las demandas son arreglos (pasajeros por día)."""
    di = np.ceil(np.maximum(np.asarray(dem_ida, float), 0) / (p["cap_ida"] * p["ocupacion"]))
    dv = np.ceil(np.maximum(np.asarray(dem_vuelta, float), 0) / (p["cap_vuelta"] * p["ocupacion"]))
    veh = np.ceil(np.maximum(di, dv) / p["vueltas"])
    turnos = (di + dv) * p["t_trayecto"] / p["jornada_diaria"]
    factor_semana = p["dias_operacion"] * p["jornada_diaria"] / p["jornada_semanal"]
    cond = np.ceil(turnos * factor_semana / (1 - p["ausentismo"])) * p["tripulacion"]
    return {"despachos_ida": di, "despachos_vuelta": dv, "vehiculos": veh, "conductores": cond}


def tabla_pares(preds, rutas):
    """Predicciones en formato ancho por par: una fila por (par, origen, fecha, h) con y, yhat, q90 de ida y vuelta."""
    r = rutas.copy()
    r["sentido"] = np.where(r.groupby("par_id").cumcount() == 0, "ida", "vuelta")
    p = preds.merge(r[["ruta_id", "par_id", "sentido"]], left_on="ruta", right_on="ruta_id")
    w = p.pivot_table(index=["par_id", "origen", "fecha", "h"], columns="sentido", values=["y", "yhat", "q90", "valido"], aggfunc="first")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    return w.reset_index()


def pares(rutas):
    """Lista de (par_id, ruta_ida, ruta_vuelta) en el orden del archivo de rutas."""
    out = []
    for par, g in rutas.groupby("par_id", sort=False):
        out.append((par, g["ruta_id"].iloc[0], g["ruta_id"].iloc[1]))
    return out
