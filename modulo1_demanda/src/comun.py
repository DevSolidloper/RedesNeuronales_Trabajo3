"""Utilidades comunes del Módulo 1: raíz del repo, configuración y consultas a la API SoQL."""
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

# Raíz del repositorio, resuelta a partir de este archivo (modulo1_demanda/src/comun.py).
RAIZ = Path(__file__).resolve().parents[2]

# Permite `import common` (utilidades compartidas en <raíz>/common) al ejecutar los scripts de src/.
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))


def cargar_config(ruta_config):
    """Lee el YAML de configuración."""
    with open(ruta_config, encoding="utf-8") as f:
        return yaml.safe_load(f)


def dir_salida(cfg, clave):
    """Devuelve (y crea) una carpeta de salida relativa a la raíz del repo."""
    d = RAIZ / cfg["salidas"][clave]
    d.mkdir(parents=True, exist_ok=True)
    return d


def url_metadatos(cfg, dataset_id=None):
    f = cfg["fuente"]
    return f["url_base"] + f["plantilla_metadatos"].format(id=dataset_id or f["dataset_id"])


def url_recurso(cfg, dataset_id=None):
    f = cfg["fuente"]
    return f["url_base"] + f["plantilla_recurso"].format(id=dataset_id or f["dataset_id"])


def _cabeceras(cfg):
    token = os.environ.get(cfg["fuente"]["variable_entorno_token"])
    return {"X-App-Token": token} if token else {}


def obtener_json(url, cfg, params=None):
    """GET con reintentos y backoff exponencial. Devuelve el JSON decodificado."""
    f = cfg["fuente"]
    ultimo = None
    for intento in range(f["reintentos"]):
        try:
            r = requests.get(url, params=params, headers=_cabeceras(cfg), timeout=f["timeout_s"])
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                ultimo = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            else:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        except (requests.Timeout, requests.ConnectionError) as e:
            ultimo = e
        espera = f["espera_base_s"] * 2 ** intento
        print(f"    intento {intento + 1}/{f['reintentos']} falló ({ultimo}); reintentando en {espera}s", flush=True)
        time.sleep(espera)
    raise ultimo


def consulta_paginada(cfg, select, where=None, group=None, order=None, etiqueta="", dataset_id=None):
    """Ejecuta una consulta SoQL paginando con $limit/$offset. Devuelve un DataFrame (todo texto)."""
    url = url_recurso(cfg, dataset_id)
    n = cfg["fuente"]["tamano_pagina"]
    filas, offset = [], 0
    while True:
        params = {"$select": select, "$limit": n, "$offset": offset}
        if where:
            params["$where"] = where
        if group:
            params["$group"] = group
        if order:
            params["$order"] = order
        t0 = time.time()
        pagina = obtener_json(url, cfg, params)
        filas.extend(pagina)
        print(f"  [{etiqueta}] offset={offset} filas={len(pagina)} ({time.time() - t0:.1f}s)", flush=True)
        if len(pagina) < n:
            break
        offset += n
    return pd.DataFrame(filas)


def consulta_por_anios(cfg, select, where, group, order, fecha_inicio, fecha_fin, etiqueta=""):
    """Consulta agregada completa; si falla (p. ej. timeout) y está permitido, la repite año por año.

    Devuelve (DataFrame, dividida). Si fue dividida, el llamador debe reagregar si el agrupamiento
    no incluye la fecha.
    """
    try:
        return consulta_paginada(cfg, select, where, group, order, etiqueta), False
    except Exception as e:  # noqa: BLE001
        if not cfg["fuente"]["dividir_por_anio_si_falla"]:
            raise
        print(f"  [{etiqueta}] falló ({e}); dividiendo por año", flush=True)
    partes = []
    for anio in range(pd.Timestamp(fecha_inicio).year, pd.Timestamp(fecha_fin).year + 1):
        a = max(pd.Timestamp(fecha_inicio), pd.Timestamp(f"{anio}-01-01"))
        b = min(pd.Timestamp(fecha_fin), pd.Timestamp(f"{anio}-12-31"))
        w_anio = f"fecha_despacho between '{a:%Y-%m-%d}T00:00:00' and '{b:%Y-%m-%d}T23:59:59'"
        w = f"({where}) AND {w_anio}" if where else w_anio
        partes.append(consulta_paginada(cfg, select, w, group, order, f"{etiqueta} {anio}"))
    return pd.concat(partes, ignore_index=True), True


def guardar_json(obj, ruta):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def leer_periodo(cfg):
    """Periodo resuelto y rutas seleccionadas, escritos por descargar.py."""
    return leer_json(dir_salida(cfg, "dir_processed") / "m1_periodo.json")


def marcar_meses_incompletos(cob, umbral, inicio, hasta):
    """Marca como incompletos los meses con menos filas que umbral x mediana mensual de filas.

    cob: DataFrame con columnas mes (AAAA-MM), filas, pasajeros. Se consideran todos los meses entre `inicio` y `hasta`
    (fechas); los meses sin ninguna fila cuentan con 0 filas y los posteriores a `hasta` (fechas erróneas) se descartan.
    Devuelve (cob con columnas incompleto y umbral_filas, mediana de filas mensuales).
    """
    meses = pd.period_range(pd.Timestamp(inicio), pd.Timestamp(hasta), freq="M").strftime("%Y-%m")
    cob = (cob.set_index("mes")[["filas", "pasajeros"]].reindex(meses).fillna(0)
           .rename_axis("mes").reset_index())
    mediana = float(cob["filas"].median())
    cob["umbral_filas"] = umbral * mediana
    cob["incompleto"] = cob["filas"] < cob["umbral_filas"]
    return cob, mediana


def fecha_fin_ultimo_mes_completo(cob):
    """Último día del último mes marcado como completo."""
    ultimo = cob.loc[~cob["incompleto"], "mes"].max()
    return (pd.Timestamp(ultimo + "-01") + pd.offsets.MonthEnd(0)).date()


ORDEN_PARTICIONES = ["entrenamiento", "validacion", "prueba", "prueba_fuera_de_tiempo"]


def particiones_resueltas(cfg, fecha_fin):
    """Lista ordenada [(nombre, inicio, fin)] con pronostico_app calculado a partir de fecha_fin. Valida orden y traslapes."""
    pc = cfg["particion"]
    lst = [(n, pd.Timestamp(pc[n]["inicio"]), pd.Timestamp(pc[n]["fin"])) for n in ORDEN_PARTICIONES]
    ff = pd.Timestamp(fecha_fin)
    lst.append(("pronostico_app", ff + pd.Timedelta(days=1), ff + pd.Timedelta(days=int(pc["horizonte_dias"]))))
    for n, a, b in lst:
        if a > b:
            raise ValueError(f"Partición '{n}': inicio {a.date()} posterior a fin {b.date()}")
    for (n1, a1, b1), (n2, a2, b2) in zip(lst, lst[1:]):
        if a2 <= b1:
            raise ValueError(f"Particiones '{n1}' ({a1.date()} a {b1.date()}) y '{n2}' ({a2.date()} a {b2.date()}) "
                             f"se traslapan o no están ordenadas")
    return lst


def asignar_particion(fechas, cfg, fecha_fin=None):
    """Nombre de partición de cada fecha ("sin_uso" si no cae en ninguna).

    fecha_fin: último día del periodo (por defecto periodo.fecha_fin de la config, que debe estar definido).
    """
    if fecha_fin is None:
        fecha_fin = cfg["periodo"]["fecha_fin"]
    if fecha_fin is None:
        raise ValueError("Se requiere fecha_fin (periodo.fecha_fin es null): pásela como argumento")
    f = pd.to_datetime(pd.Series(fechas)).reset_index(drop=True)
    out = pd.Series("sin_uso", index=f.index, dtype=object)
    for n, a, b in particiones_resueltas(cfg, fecha_fin):
        out[(f >= a) & (f <= b)] = n
    return out.to_numpy()


def aviso(msg):
    print(msg, file=sys.stderr, flush=True)
