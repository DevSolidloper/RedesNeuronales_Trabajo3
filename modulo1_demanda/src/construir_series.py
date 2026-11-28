"""Construye las series diarias ruta-día con calendario completo y banderas de anomalía (solo marcan).

Uso: python modulo1_demanda/src/construir_series.py --config modulo1_demanda/configs/datos.yaml
"""
import argparse

import numpy as np
import pandas as pd

import comun

ESCALA_MAD = 1.4826  # constante para que MAD sea consistente con la desviación estándar bajo normalidad


def puntaje_robusto(x, ventana, min_periodos, piso_mad_frac):
    """|x - mediana móvil| / (1.4826 * MAD_ef), ventana centrada, con MAD_ef = max(MAD, piso_mad_frac * mediana, 1).

    Los NaN de x (días sin dato o de periodos incompletos) no entran a la ventana. NaN si hay pocos datos.
    """
    s = pd.Series(x)
    med = s.rolling(ventana, center=True, min_periods=min_periodos).median()
    mad = s.rolling(ventana, center=True, min_periods=min_periodos).apply(
        lambda w: np.nanmedian(np.abs(w - np.nanmedian(w))), raw=True)
    mad_ef = np.maximum(np.maximum(mad, piso_mad_frac * med), 1.0)
    return ((s - med).abs() / (ESCALA_MAD * mad_ef)).where(s.notna()).to_numpy()


def construir(cfg):
    proc = comun.dir_salida(cfg, "dir_processed")
    per = comun.leer_periodo(cfg)
    tipos = cfg["rutas"]["tipos_despacho"]
    an = cfg["anomalias"]

    det = pd.read_csv(proc / "m1_diario_detalle.csv", dtype={"origen": str, "destino": str}, parse_dates=["fecha"])
    det = det[det["tipo_despacho"].isin(tipos)]
    ag = det.groupby(["origen", "destino", "fecha"], as_index=False).agg(
        pasajeros=("pasajeros", "sum"), despachos=("despachos", "sum"), registros=("registros", "sum"),
        registros_cero_pasajeros=("registros_cero_pasajeros", "sum"),
        despachos_cero_pasajeros=("despachos_cero_pasajeros", "sum"))

    cob = pd.read_csv(proc / "m1_cobertura_mensual.csv")
    meses_inc = set(cob.loc[cob["incompleto"], "mes"])

    calendario = pd.date_range(per["fecha_inicio"], per["fecha_fin"], freq="D", name="fecha")
    div = pd.read_csv(proc / "divipola_municipios.csv", dtype=str)
    nombres = dict(zip(div["codigo_municipio"], div["nombre_municipio"]))

    partes = []
    for rid in per["rutas"]:
        o, d = rid.split("-")
        r = ag[(ag["origen"] == o) & (ag["destino"] == d)].set_index("fecha").reindex(calendario)
        r["dia_sin_registro"] = r["registros"].isna()
        for c in ("registros", "registros_cero_pasajeros", "despachos_cero_pasajeros"):
            r[c] = r[c].fillna(0)  # sin registro: 0 registros; pasajeros y despachos quedan NaN
        r["origen"], r["destino"], r["ruta_id"] = o, d, rid
        r["nombre_origen"], r["nombre_destino"] = nombres.get(o), nombres.get(d)
        r["periodo_incompleto"] = r.index.strftime("%Y-%m").isin(meses_inc)
        r["prop_despachos_cero"] = r["despachos_cero_pasajeros"] / r["despachos"].where(r["despachos"] > 0)
        r["flag_cero_pasajeros"] = (r["despachos"] > 0) & (r["pasajeros"] == 0)
        r["flag_prop_cero_alta"] = (r["prop_despachos_cero"] > an["umbral_prop_cero"]).fillna(False)
        ocup = r["pasajeros"] / r["despachos"].where(r["despachos"] > 0)
        r["flag_ocupacion_imposible"] = (ocup > an["umbral_ocupacion_imposible"]).fillna(False)
        x = r["pasajeros"].where(~r["periodo_incompleto"])  # los periodos incompletos no entran a la ventana
        r["puntaje_robusto"] = puntaje_robusto(x.to_numpy(), an["ventana_dias"], an["min_periodos_ventana"],
                                               an["piso_mad_frac"])
        r["flag_atipico"] = (r["puntaje_robusto"] > an["umbral_puntaje_robusto"]).fillna(False)
        partes.append(r.reset_index())

    s = pd.concat(partes, ignore_index=True)
    s["particion"] = comun.asignar_particion(s["fecha"], cfg, per["fecha_fin"])
    cols = ["fecha", "origen", "destino", "ruta_id", "nombre_origen", "nombre_destino", "pasajeros", "despachos",
            "registros", "registros_cero_pasajeros", "despachos_cero_pasajeros", "prop_despachos_cero",
            "dia_sin_registro", "periodo_incompleto", "flag_cero_pasajeros", "flag_prop_cero_alta", "flag_ocupacion_imposible", "flag_atipico", "puntaje_robusto", "particion"]
    s = s[cols]
    s.to_csv(proc / "m1_series_diarias.csv", index=False, encoding="utf-8")
    print(f"Series diarias: {len(s)} filas, {s['ruta_id'].nunique()} rutas -> m1_series_diarias.csv", flush=True)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="ruta al YAML de configuración")
    args = ap.parse_args(argv)
    construir(comun.cargar_config(args.config))


if __name__ == "__main__":
    main()
