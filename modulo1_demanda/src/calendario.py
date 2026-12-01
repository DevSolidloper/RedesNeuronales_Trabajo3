"""Calendario exógeno del Módulo 1: festivos de Colombia (Ley 51 de 1983), puentes, Semana Santa y temporadas.

Genera data/processed/m1_calendario.csv con una fila por día. Reglas y fuentes en configs/calendario.yaml.

Fuente de los festivos: Ley 51 de 1983, artículo 1 (inciso 1: lista de festivos; inciso 2: traslado al lunes siguiente
de los que no caen en lunes). Los días que dependen de Pascua (Jueves y Viernes Santo, Ascensión, Corpus Christi y
Sagrado Corazón) se calculan con desfases litúrgicos respecto al Domingo de Resurrección (ver calendario.yaml).

Uso: python modulo1_demanda/src/calendario.py --config modulo1_demanda/configs/datos.yaml
(la ruta de calendario.yaml se toma de la clave calendario.config de datos.yaml, o de --config-calendario)
"""
import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

import comun


def pascua(anio):
    """Domingo de Resurrección (calendario gregoriano), algoritmo anónimo de Meeus/Jones/Butcher."""
    a = anio % 19
    b, c = divmod(anio, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ll = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ll) // 451
    mes, dia = divmod(h + ll - 7 * m + 114, 31)
    return date(anio, mes, dia + 1)


def lunes_siguiente(d):
    """Ley 51 de 1983, art. 1, inciso 2: si no cae en lunes pasa al lunes siguiente (domingo incluido)."""
    return d + timedelta(days=(7 - d.weekday()) % 7)


def festivos_anio(anio, cfg_cal):
    """Dict {date: nombre} de los festivos del año según la Ley 51 de 1983 (ver calendario.yaml)."""
    fest = {}

    def agregar(d, nombre):
        fest[d] = f"{fest[d]} / {nombre}" if d in fest else nombre

    cf = cfg_cal["festivos"]
    for x in cf["fijos"]:
        agregar(date(anio, x["mes"], x["dia"]), x["nombre"])
    for x in cf["trasladables_por_fecha"]:
        agregar(lunes_siguiente(date(anio, x["mes"], x["dia"])), x["nombre"])
    p = pascua(anio)
    for x in cf["desfases_pascua"]["fijos"]:
        agregar(p + timedelta(days=x["desfase"]), x["nombre"])
    for x in cf["desfases_pascua"]["trasladables"]:
        agregar(lunes_siguiente(p + timedelta(days=x["desfase"])), x["nombre"])
    return fest


def _en_rango_dia_mes(fechas, inicio, fin):
    """Verdadero si (mes, día) está en [inicio, fin] ('MM-DD'); admite rangos que cruzan el año."""
    clave = fechas.dt.month * 100 + fechas.dt.day
    a, b = (int(s.replace("-", "")) for s in (inicio, fin))
    return ((clave >= a) | (clave <= b)) if a > b else ((clave >= a) & (clave <= b))


def construir_calendario(cfg_cal):
    """DataFrame con una fila por día del periodo y las variables de calendario."""
    ini, fin = pd.Timestamp(cfg_cal["periodo"]["fecha_inicio"]), pd.Timestamp(cfg_cal["periodo"]["fecha_fin"])
    # Se calculan años de margen para que los vecinos del primer y último día estén definidos.
    fest = {}
    for anio in range(ini.year - 1, fin.year + 2):
        fest.update(festivos_anio(anio, cfg_cal))
    fechas = pd.date_range(ini, fin, freq="D")
    f = pd.Series(fechas)
    dfest = pd.Series(pd.to_datetime(list(fest.keys())))

    def es_fest(s):
        return s.isin(dfest)

    c = pd.DataFrame({"fecha": fechas})
    c["dia_semana"] = f.dt.day_of_week
    c["es_fin_de_semana"] = c["dia_semana"] >= 5
    c["es_festivo"] = es_fest(f)
    nombres = {pd.Timestamp(k): v for k, v in fest.items()}
    c["nombre_festivo"] = f.map(nombres).fillna("")

    # Puentes: fines de semana largos con lunes festivo (sáb, dom y lunes) o con viernes festivo (vie, sáb y dom).
    lunes_fest = c["es_festivo"] & (c["dia_semana"] == 0)
    vier_fest = c["es_festivo"] & (c["dia_semana"] == 4)
    puente = lunes_fest | vier_fest
    for k in (1, 2):
        puente |= lunes_fest.shift(-k, fill_value=False)   # sábado y domingo previos a un lunes festivo
        puente |= vier_fest.shift(k, fill_value=False)     # sábado y domingo posteriores a un viernes festivo
    c["es_puente"] = puente
    # Viernes previo a un lunes festivo (se evalúa con la lista de festivos, que cubre años de margen).
    f3 = f + pd.Timedelta(days=3)
    c["vispera_puente"] = (c["dia_semana"] == 4) & es_fest(f3) & (f3.dt.day_of_week == 0)
    c["dia_antes_festivo"] = es_fest(f + pd.Timedelta(days=1))
    c["dia_despues_festivo"] = es_fest(f - pd.Timedelta(days=1))

    # Semana Santa: domingo de Ramos (Pascua - 7) a domingo de Resurrección.
    pas = f.dt.year.map(lambda y: pd.Timestamp(pascua(y)))
    dif = (f - pas).dt.days
    c["semana_santa"] = (dif >= -7) & (dif <= 0)
    c["es_jueves_o_viernes_santo"] = dif.isin([-3, -2])

    ts = cfg_cal["temporada_fin_de_anio"]
    c["temporada_fin_de_anio"] = _en_rango_dia_mes(f, ts["inicio"], ts["fin"])
    vm = cfg_cal["vacaciones_escolares_mitad_anio"]
    c["vacaciones_escolares_mitad_anio"] = _en_rango_dia_mes(f, vm["inicio"], vm["fin"])

    ro = cfg_cal["receso_escolar_octubre"]
    c["receso_escolar_octubre"] = False
    for anio in sorted(set(f.dt.year)):
        festivo = pd.Timestamp(lunes_siguiente(date(anio, ro["mes_festivo"], ro["dia_festivo"])))
        a = festivo - pd.Timedelta(days=ro["desde_dias_antes"])
        b = festivo - pd.Timedelta(days=ro["hasta_dias_antes"])
        c.loc[(c["fecha"] >= a) & (c["fecha"] <= b), "receso_escolar_octubre"] = True

    c["mes"] = f.dt.month
    c["dia_del_anio"] = f.dt.day_of_year
    cic = cfg_cal["ciclicos"]
    c["dia_semana_sin"] = np.sin(2 * np.pi * c["dia_semana"] / cic["periodo_semana"])
    c["dia_semana_cos"] = np.cos(2 * np.pi * c["dia_semana"] / cic["periodo_semana"])
    c["dia_del_anio_sin"] = np.sin(2 * np.pi * c["dia_del_anio"] / cic["periodo_anio"])
    c["dia_del_anio_cos"] = np.cos(2 * np.pi * c["dia_del_anio"] / cic["periodo_anio"])
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="ruta a datos.yaml")
    ap.add_argument("--config-calendario", default=None, help="ruta a calendario.yaml (por defecto la de datos.yaml)")
    a = ap.parse_args(argv)
    cfg = comun.cargar_config(a.config)
    ruta_cal = a.config_calendario or (comun.RAIZ / cfg["calendario"]["config"])
    cal = construir_calendario(comun.cargar_config(ruta_cal))
    salida = comun.dir_salida(cfg, "dir_processed") / "m1_calendario.csv"
    cal.to_csv(salida, index=False, encoding="utf-8")
    print(f"Calendario: {len(cal)} días ({cal['fecha'].min():%Y-%m-%d} a {cal['fecha'].max():%Y-%m-%d}), "
          f"{int(cal['es_festivo'].sum())} festivos -> {salida}")


if __name__ == "__main__":
    main()
