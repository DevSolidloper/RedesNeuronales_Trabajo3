"""Descarga de datos del Módulo 1 mediante consultas agregadas SoQL (el dataset crudo tiene ~49 M de filas).

Uso: python modulo1_demanda/src/descargar.py --config modulo1_demanda/configs/datos.yaml
"""
import argparse
from datetime import date, timedelta

import pandas as pd

import comun
from rutas import ruta_id, rutas_desde_lista, seleccionar_pares

COLS_DIA = ["fecha_despacho", "municipio_origen_ruta", "municipio_destino_ruta",
            "tipo_despacho", "clase_vehiculo", "nivel_servicio"]


def descargar_cobertura(cfg, inicio, hoy):
    """Filas y pasajeros nacionales por mes (todo el dataset). Marca los meses incompletos y guarda el CSV."""
    print("Cobertura mensual...", flush=True)
    g = "date_trunc_ym(fecha_despacho)"
    df = comun.consulta_paginada(cfg, f"{g} AS mes, count(*) AS filas, sum(pasajeros) AS pasajeros",
                                 where="fecha_despacho IS NOT NULL", group=g, order=g, etiqueta="cobertura mensual")
    df["mes"] = df["mes"].str[:7]
    df = num(df, ["filas", "pasajeros"])
    df = df[df["mes"] <= f"{hoy:%Y-%m}"]  # descarta fechas futuras erróneas (p. ej. 6202)
    hasta = pd.Timestamp(df["mes"].max() + "-01")  # último mes con datos (no se cuentan meses posteriores a la última carga)
    cob, mediana = comun.marcar_meses_incompletos(df, cfg["periodo"]["umbral_cobertura_mensual"], inicio, hasta)
    cob.to_csv(comun.dir_salida(cfg, "dir_processed") / "m1_cobertura_mensual.csv", index=False, encoding="utf-8")
    inc = cob.loc[cob["incompleto"], "mes"].tolist()
    print(f"  mediana mensual de filas: {mediana:,.0f}; meses incompletos ({len(inc)}): {', '.join(inc)}", flush=True)
    return cob


def guardar_metadatos(cfg, dataset_id, nombre_archivo, hoy):
    meta = comun.obtener_json(comun.url_metadatos(cfg, dataset_id), cfg)
    out = dict(meta)
    out["fecha_descarga_metadatos"] = hoy.isoformat()
    comun.guardar_json(out, comun.dir_salida(cfg, "dir_processed") / nombre_archivo)
    return meta


def num(df, cols):
    for c in cols:
        if c in df:
            df[c] = pd.to_numeric(df[c])
    return df


def resumen_calidad(cfg, inicio, fin, hoy):
    """Resumen general de calidad (consultas agregadas sin filtrar por fecha)."""
    q = lambda **kw: comun.consulta_paginada(cfg, **kw)  # noqa: E731
    print("Resumen de calidad del dataset...", flush=True)
    g = q(select="count(*) AS n, min(fecha_despacho) AS fecha_min, max(fecha_despacho) AS fecha_max", etiqueta="general").iloc[0]
    fin_s = f"{fin:%Y-%m-%d}T23:59:59"
    ini_s = f"{inicio:%Y-%m-%d}T00:00:00"
    antes = int(q(select="count(*) AS n", where=f"fecha_despacho < '{ini_s}'", etiqueta="antes inicio").iloc[0]["n"])
    despues = int(q(select="count(*) AS n", where=f"fecha_despacho > '{fin_s}'", etiqueta="después fin").iloc[0]["n"])
    futuras = int(q(select="count(*) AS n", where=f"fecha_despacho > '{hoy:%Y-%m-%d}T23:59:59'", etiqueta="futuras").iloc[0]["n"])
    ceros = q(select="count(*) AS n, sum(despachos) AS despachos_total", where="pasajeros = 0 AND despachos > 0", etiqueta="ceros").iloc[0]
    out = {
        "fecha_consulta": hoy.isoformat(),
        "total_filas": int(g["n"]), "fecha_min": g["fecha_min"], "fecha_max": g["fecha_max"],
        "periodo_config": {"inicio": inicio.isoformat(), "fin": fin.isoformat()},
        "filas_antes_de_inicio": antes, "filas_despues_de_fin": despues,
        "filas_fuera_de_periodo": antes + despues, "filas_con_fecha_futura": futuras,
        "filas_pasajeros_cero_con_despachos": int(ceros["n"]),
        "despachos_en_filas_pasajeros_cero": float(ceros["despachos_total"]) if pd.notna(ceros["despachos_total"]) else 0.0,
    }
    for col in ("tipo_despacho", "clase_vehiculo", "nivel_servicio"):
        d = q(select=f"{col} AS valor, count(*) AS n, sum(pasajeros) AS pasajeros", group=col, order=col, etiqueta=col)
        d = num(d, ["n", "pasajeros"]).fillna({"valor": "(nulo)"})
        out[f"distribucion_{col}"] = d.to_dict("records")
    for col, clave in (("municipio_origen_ruta", "origen"), ("municipio_destino_ruta", "destino")):
        d = q(select=f"length({col}) AS longitud, count(*) AS n", group="longitud", order="longitud", etiqueta=f"longitud {clave}")
        out[f"longitudes_codigo_{clave}"] = num(d, ["longitud", "n"]).to_dict("records")
    return out


def resumen_rutas(cfg, inicio, fin, tipos):
    """Totales por ruta (origen, destino) en el periodo y los tipos de despacho de la config."""
    tipos_sql = ",".join(f"'{t}'" for t in tipos)
    where = (f"fecha_despacho between '{inicio:%Y-%m-%d}T00:00:00' and '{fin:%Y-%m-%d}T23:59:59' "
             f"AND tipo_despacho in ({tipos_sql})")
    select = ("municipio_origen_ruta AS origen, municipio_destino_ruta AS destino, sum(pasajeros) AS pasajeros, "
              "sum(despachos) AS despachos, count(*) AS registros, min(fecha_despacho) AS fecha_min, "
              "max(fecha_despacho) AS fecha_max")
    g = "municipio_origen_ruta, municipio_destino_ruta"
    df, dividida = comun.consulta_por_anios(cfg, select, where, g, g, inicio, fin, "resumen rutas")
    df = num(df, ["pasajeros", "despachos", "registros"])
    if dividida:  # reagregar los años
        df = df.groupby(["origen", "destino"], as_index=False).agg(
            pasajeros=("pasajeros", "sum"), despachos=("despachos", "sum"), registros=("registros", "sum"),
            fecha_min=("fecha_min", "min"), fecha_max=("fecha_max", "max"))
    return df.sort_values("pasajeros", ascending=False).reset_index(drop=True)


def rutas_con_datos_en_mes(cfg, mes_ini, mes_fin, tipos, etiqueta):
    """Conjunto de ruta_id con al menos un registro entre mes_ini y mes_fin (consulta agregada)."""
    tipos_sql = ",".join(f"'{t}'" for t in tipos)
    where = (f"fecha_despacho between '{mes_ini:%Y-%m-%d}T00:00:00' and '{mes_fin:%Y-%m-%d}T23:59:59' "
             f"AND tipo_despacho in ({tipos_sql})")
    g = "municipio_origen_ruta, municipio_destino_ruta"
    df = comun.consulta_paginada(cfg, "municipio_origen_ruta AS origen, municipio_destino_ruta AS destino, sum(pasajeros) AS p",
                                 where, g, g, etiqueta)
    return {ruta_id(o, d) for o, d in zip(df["origen"], df["destino"])}


def clausula_rutas(rutas):
    return "(" + " OR ".join(f"(municipio_origen_ruta='{o}' AND municipio_destino_ruta='{d}')"
                             for o, d in rutas) + ")"


def descargar_diario(cfg, rutas, inicio, fin, tipos):
    """Datos diarios por ruta x tipo x clase x nivel, y la misma consulta restringida a pasajeros=0 con despachos>0."""
    tipos_sql = ",".join(f"'{t}'" for t in tipos)
    base = (f"fecha_despacho between '{inicio:%Y-%m-%d}T00:00:00' and '{fin:%Y-%m-%d}T23:59:59' "
            f"AND tipo_despacho in ({tipos_sql}) AND {clausula_rutas(rutas)}")
    g = ", ".join(COLS_DIA)
    ren = "fecha_despacho, municipio_origen_ruta AS origen, municipio_destino_ruta AS destino, tipo_despacho, clase_vehiculo, nivel_servicio"
    d, _ = comun.consulta_por_anios(
        cfg, ren + ", sum(despachos) AS despachos, sum(pasajeros) AS pasajeros, count(*) AS registros",
        base, g, g, inicio, fin, "diario")
    z, _ = comun.consulta_por_anios(
        cfg, ren + ", count(*) AS registros_cero_pasajeros, sum(despachos) AS despachos_cero_pasajeros",
        base + " AND pasajeros = 0 AND despachos > 0", g, g, inicio, fin, "diario ceros")
    return d, z


def descargar_divipola(cfg, hoy):
    print("DIVIPOLA...", flush=True)
    meta = guardar_metadatos(cfg, cfg["fuente"]["divipola_dataset_id"],
                             f"metadata_{cfg['fuente']['divipola_dataset_id']}.json", hoy)
    print(f"  atribución: {meta.get('attribution')} | nombre: {meta.get('name')}", flush=True)
    df = comun.consulta_paginada(cfg, "cod_dpto, dpto, cod_mpio, nom_mpio, tipo_municipio", etiqueta="divipola",
                                 order="cod_mpio", dataset_id=cfg["fuente"]["divipola_dataset_id"])
    df = df.rename(columns={"cod_mpio": "codigo_municipio", "nom_mpio": "nombre_municipio",
                            "cod_dpto": "codigo_departamento", "dpto": "nombre_departamento"})
    df = df[["codigo_municipio", "nombre_municipio", "codigo_departamento", "nombre_departamento", "tipo_municipio"]]
    df.to_csv(comun.dir_salida(cfg, "dir_processed") / "divipola_municipios.csv", index=False, encoding="utf-8")
    print(f"  {len(df)} municipios guardados", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="ruta al YAML de configuración")
    args = ap.parse_args(argv)
    cfg = comun.cargar_config(args.config)
    proc, raw = comun.dir_salida(cfg, "dir_processed"), comun.dir_salida(cfg, "dir_raw")
    hoy = date.today()
    sid = cfg["fuente"]["dataset_id"]

    print("Metadatos...", flush=True)
    meta = guardar_metadatos(cfg, sid, f"metadata_{sid}.json", hoy)

    inicio = date.fromisoformat(cfg["periodo"]["fecha_inicio"])
    fin_cfg = cfg["periodo"]["fecha_fin"]
    cob = descargar_cobertura(cfg, inicio, hoy)
    fin = date.fromisoformat(str(fin_cfg)) if fin_cfg else comun.fecha_fin_ultimo_mes_completo(cob)
    tipos = cfg["rutas"]["tipos_despacho"]
    print(f"Periodo: {inicio} a {fin}; tipos de despacho: {tipos}", flush=True)

    calidad = resumen_calidad(cfg, inicio, fin, hoy)
    comun.guardar_json(calidad, proc / "m1_calidad_dataset.json")

    print("Resumen por ruta...", flush=True)
    res = resumen_rutas(cfg, inicio, fin, tipos)
    res.to_csv(proc / "m1_resumen_rutas.csv", index=False, encoding="utf-8")
    print(f"  {len(res)} rutas en el periodo", flush=True)

    if cfg["rutas"]["rutas_manuales"]:
        sel = rutas_desde_lista(cfg["rutas"]["rutas_manuales"], res)
        print(f"Rutas manuales: {len(sel)}", flush=True)
    else:
        pm = pu = None
        if cfg["rutas"]["exigir_primer_ultimo_mes"]:
            ult_ini = fin.replace(day=1)
            pm = rutas_con_datos_en_mes(cfg, inicio, (inicio.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1),
                                        tipos, "rutas primer mes")
            pu = rutas_con_datos_en_mes(cfg, ult_ini, fin, tipos, "rutas último mes")
        sel = seleccionar_pares(res, cfg["rutas"]["top_n_pares"], pm, pu)
    print(sel.to_string(index=False), flush=True)
    sel.to_csv(proc / "m1_rutas_seleccionadas.csv", index=False, encoding="utf-8")

    print("Datos diarios de las rutas seleccionadas...", flush=True)
    rutas = list(zip(sel["origen"], sel["destino"]))
    d, z = descargar_diario(cfg, rutas, inicio, fin, tipos)
    d.to_csv(raw / "m1_diario_raw.csv", index=False, encoding="utf-8")
    z.to_csv(raw / "m1_diario_ceros_raw.csv", index=False, encoding="utf-8")
    d = num(d, ["despachos", "pasajeros", "registros"])
    z = num(z, ["registros_cero_pasajeros", "despachos_cero_pasajeros"])
    claves = ["fecha_despacho", "origen", "destino", "tipo_despacho", "clase_vehiculo", "nivel_servicio"]
    det = d.merge(z, on=claves, how="left")
    det[["registros_cero_pasajeros", "despachos_cero_pasajeros"]] = \
        det[["registros_cero_pasajeros", "despachos_cero_pasajeros"]].fillna(0)
    det["fecha_despacho"] = det["fecha_despacho"].str[:10]
    det = det.rename(columns={"fecha_despacho": "fecha"}).sort_values(
        ["origen", "destino", "fecha", "tipo_despacho", "clase_vehiculo", "nivel_servicio"])
    det.to_csv(proc / "m1_diario_detalle.csv", index=False, encoding="utf-8")
    print(f"  {len(det)} filas de detalle diario", flush=True)

    descargar_divipola(cfg, hoy)

    comun.guardar_json({
        "fecha_descarga": hoy.isoformat(), "fecha_inicio": inicio.isoformat(), "fecha_fin": fin.isoformat(),
        "tipos_despacho": tipos, "dataset_id": sid, "rowsUpdatedAt": meta["rowsUpdatedAt"],
        "umbral_cobertura_mensual": cfg["periodo"]["umbral_cobertura_mensual"],
        "meses_incompletos": cob.loc[cob["incompleto"], "mes"].tolist(),
        "rutas": sel["ruta_id"].tolist(),
    }, proc / "m1_periodo.json")
    print("Descarga terminada.", flush=True)


if __name__ == "__main__":
    main()
