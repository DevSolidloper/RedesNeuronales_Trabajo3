"""Construcción de muestras para los modelos de pronóstico del Módulo 1.

REGLA DEL ENUNCIADO (se respeta en todo este archivo): el origen de pronóstico t es el fin del día t. Para pronosticar
t+1 ... t+H solo se dispone de (1) la historia de la demanda y hasta el día t y (2) el calendario futuro (festivos,
puentes, temporadas: determinista y publicado con anticipación). Nada más: ninguna entrada puede tener fecha > t salvo el
calendario de los días objetivo. `construir_muestras` lo verifica con asserts.

Entradas por muestra (ruta r, origen t):
  (a) hist:     L días de historia de y/s_r (con imputación causal) + indicador de dato imputado.
  (b) hist_cal: variables de calendario de esos L días.
  (c) fut_cal:  variables de calendario de los H días futuros.
  (d) lag:      rezago anual y[t+h-364]/s_r y su indicador de disponibilidad (0 si cae en un mes incompleto o sin registro).
  (e) ruta:     índice de la ruta (para embedding o one-hot).
Objetivos: y[t+h] sin imputar, con máscara (False en días sin registro, de periodo incompleto o con una anomalía de
`muestras.enmascarar_anomalias`, p. ej. despachos normales con más de 50 % de ellos en cero pasajeros = falla de reporte):
esos días no entran a la pérdida, a las métricas, a s_r ni a la escala del MASE, y en las entradas se tratan como faltantes.

Imputación de las ENTRADAS (nunca de los objetivos): huecos de hasta `max_hueco_interpolacion` días se interpolan
linealmente; el resto, o los huecos cuyo extremo derecho es posterior a t, se rellenan con el mismo día de la semana anterior
(que es causal). Así la imputación nunca usa información posterior a t.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import comun


@dataclass
class Datos:
    """Series diarias de todas las rutas alineadas con el calendario (eje de tiempo = `fechas`)."""
    rutas: list
    fechas: pd.DatetimeIndex            # calendario completo (incluye días posteriores al último dato)
    y_obs: np.ndarray                   # (R, T) pasajeros observados, NaN donde no hay dato
    valido: np.ndarray                  # (R, T) True si el dato existe, es de un mes completo y no es una anomalía enmascarada
    enmascarado: np.ndarray             # (R, T) True si el día sería válido pero se enmascaró por anomalía
    y_imp: np.ndarray                   # (R, T) serie con huecos interpolados (puede depender de días posteriores: ver dep)
    dep: np.ndarray                     # (R, T) último día del que depende y_imp (índice)
    y_fb: np.ndarray                    # (R, T) serie rellenada solo con información pasada (causal)
    incompleto: np.ndarray              # (T,) True si el día pertenece a un mes con reporte incompleto
    cal: np.ndarray                     # (T, C) variables de calendario
    columnas_calendario: list
    escala: np.ndarray                  # (R,) s_r = media de y en entrenamiento (días válidos)
    escala_mase: np.ndarray             # (R,) MAE dentro de muestra del ingenuo con rezago 7 en entrenamiento
    particiones: dict                   # nombre -> (índice inicial, índice final)
    n_dias_dato: int                    # número de días con dato (los posteriores son solo calendario)
    cfg: dict


@dataclass
class Muestras:
    """Conjunto de muestras (una por ruta y origen) de una partición."""
    hist: np.ndarray        # (n, L, 2): y/s imputado y bandera de imputado
    hist_cal: np.ndarray    # (n, L, C)
    fut_cal: np.ndarray     # (n, H, C)
    lag: np.ndarray         # (n, H, 2): rezago anual / s y bandera de disponibilidad
    ruta: np.ndarray        # (n,) índice de ruta
    y: np.ndarray           # (n, H) objetivo en unidades originales (0 donde no es válido)
    mask: np.ndarray        # (n, H) True si el objetivo es válido
    escala: np.ndarray      # (n,) s_r de cada muestra
    origen: np.ndarray      # (n,) índice del día de origen t

    def __len__(self):
        return len(self.ruta)


def _imputar_serie(y, valido, s, max_hueco, paso):
    """Devuelve (y_imp, dep, y_fb) de una ruta. Ver la docstring del módulo."""
    T = len(y)
    fb = np.empty(T)
    for d in range(T):
        fb[d] = y[d] if valido[d] else (fb[d - paso] if d >= paso else s)
    imp, dep = fb.copy(), np.arange(T)
    d = 0
    while d < T:
        if valido[d]:
            d += 1
            continue
        a = d
        while d < T and not valido[d]:
            d += 1
        b = d - 1
        if a > 0 and d < T and (b - a + 1) <= max_hueco:
            imp[a:b + 1] = np.interp(np.arange(a, b + 1), [a - 1, d], [y[a - 1], y[d]])
            dep[a:b + 1] = d
    return imp, dep, fb


def cargar_datos(cfg):
    """Lee series y calendario, define particiones y calcula escalas y series imputadas. `cfg` = modelos.yaml."""
    cd = cfg["datos"]
    cfg_datos = comun.cargar_config(comun.RAIZ / cd["config_datos"])
    proc = comun.dir_salida(cfg_datos, "dir_processed")
    periodo = comun.leer_periodo(cfg_datos)
    mu = cfg["muestras"]

    cal_df = pd.read_csv(proc / cd["archivo_calendario"], parse_dates=["fecha"]).set_index("fecha")
    fechas = cal_df.index
    cols = list(cd["columnas_calendario"])
    cal = cal_df[cols].astype(np.float32).to_numpy()
    T = len(fechas)

    s = pd.read_csv(proc / cd["archivo_series"], parse_dates=["fecha"])
    rutas = list(periodo["rutas"])
    R = len(rutas)
    y_obs = np.full((R, T), np.nan)
    valido = np.zeros((R, T), bool)
    enmascarado = np.zeros((R, T), bool)
    flags = list(mu.get("enmascarar_anomalias") or [])
    incompleto = np.zeros(T, bool)
    ultimo = 0
    for i, r in enumerate(rutas):
        g = s[s["ruta_id"] == r].set_index("fecha").reindex(fechas)
        ok = g["pasajeros"].notna() & ~g["dia_sin_registro"].fillna(True).astype(bool) \
            & ~g["periodo_incompleto"].fillna(True).astype(bool)
        anom = np.zeros(T, bool)
        for fl in flags:
            anom |= g[fl].fillna(False).astype(bool).to_numpy()
        enmascarado[i] = ok.to_numpy() & anom
        ok = ok & ~anom
        valido[i] = ok.to_numpy()
        y_obs[i] = np.where(ok, g["pasajeros"], np.nan)
        incompleto |= g["periodo_incompleto"].fillna(False).astype(bool).to_numpy()
        ultimo = max(ultimo, int(g["pasajeros"].notna().to_numpy().nonzero()[0].max()) + 1)

    parts = {}
    for nombre, a, b in comun.particiones_resueltas(cfg_datos, periodo["fecha_fin"]):
        if nombre in ("pronostico_app",):
            continue
        parts[nombre] = (int(fechas.get_loc(a)), int(fechas.get_loc(b)))
    i0, i1 = parts["entrenamiento"]

    escala = np.array([y_obs[i, i0:i1 + 1][valido[i, i0:i1 + 1]].mean() for i in range(R)])
    pe = int(mu["paso_estacional"])
    escala_mase = np.zeros(R)
    for i in range(R):
        v = valido[i]
        idx = np.arange(max(i0, i0 + pe), i1 + 1)
        ok = v[idx] & v[idx - pe]
        escala_mase[i] = np.abs(y_obs[i, idx[ok]] - y_obs[i, idx[ok] - pe]).mean()

    y_imp = np.zeros((R, T))
    dep = np.zeros((R, T), int)
    y_fb = np.zeros((R, T))
    for i in range(R):
        y_imp[i], dep[i], y_fb[i] = _imputar_serie(y_obs[i], valido[i], escala[i], int(mu["max_hueco_interpolacion"]), pe)
    return Datos(rutas=rutas, fechas=fechas, y_obs=y_obs, valido=valido, enmascarado=enmascarado, y_imp=y_imp, dep=dep, y_fb=y_fb,
                 incompleto=incompleto, cal=cal, columnas_calendario=cols, escala=escala, escala_mase=escala_mase,
                 particiones=parts, n_dias_dato=ultimo, cfg=cfg)


def origenes_particion(datos, nombre):
    """Índices de los orígenes t de una partición.

    Entrenamiento: todos los días con historia completa y los H objetivos dentro de la partición.
    Resto: cada `paso_origen` días desde t = inicio-1 (los objetivos empiezan el primer día de la partición; la historia
    puede venir de particiones anteriores, que sí se conoce en t), exigiendo que los H objetivos caigan dentro de ella.
    Con `particiones_omitir_ventana_incompleta` se saltan los orígenes cuya ventana de historia toca un mes incompleto.
    """
    mu = datos.cfg["muestras"]
    L, H, paso = int(mu["ventana_dias"]), int(mu["horizonte"]), int(mu["paso_origen"])
    a, b = datos.particiones[nombre]
    if nombre == "entrenamiento":
        t = np.arange(a + L - 1, b - H + 1)
    else:
        t = np.arange(a - 1, b - H + 1, paso)
    if nombre in mu["particiones_omitir_ventana_incompleta"]:
        # Ventana de chequeo fija (>= cualquier L de la búsqueda) para que todos los modelos usen los mismos orígenes
        Lc = max(L, int(mu["ventana_chequeo_incompleto"]))
        toca = np.array([datos.incompleto[max(0, ti - Lc + 1):ti + 1].any() for ti in t], bool)
        t = t[~toca]
    return t


def construir_muestras(datos, origenes, particion=None):
    """Muestras de todas las rutas para los orígenes dados (ordenadas por origen y luego por ruta).

    Si se indica `particion`, verifica que todos los objetivos caen dentro de ella. Se descartan las muestras sin ningún
    objetivo válido.
    """
    mu = datos.cfg["muestras"]
    L, H, lag_d = int(mu["ventana_dias"]), int(mu["horizonte"]), int(mu["rezago_anual_dias"])
    R = len(datos.rutas)
    origenes = np.asarray(origenes, int)
    t = np.repeat(origenes, R)
    r = np.tile(np.arange(R), len(origenes))
    n = len(t)

    iw = t[:, None] + np.arange(-L + 1, 1)[None, :]            # días de la ventana de historia
    io = t[:, None] + np.arange(1, H + 1)[None, :]             # días objetivo
    il = io - lag_d                                            # días del rezago anual
    # --- Verificaciones de fuga de información (regla del enunciado) ---
    assert iw.min() >= 0, "la ventana de historia empieza antes del primer día con dato"
    assert (iw <= t[:, None]).all(), "FUGA: una entrada de historia tiene fecha > t"
    assert (il <= t[:, None]).all(), "FUGA: el rezago anual tiene fecha > t"
    assert io.max() < len(datos.fechas), "el calendario no cubre los días objetivo"
    if particion is not None:
        a, b = datos.particiones[particion]
        assert (io.min() >= a) and (io.max() <= b), f"FUGA: un objetivo cae fuera de la partición '{particion}'"

    dep = datos.dep[r[:, None], iw]
    usar_fb = dep > t[:, None]                                  # imputación que miraría el futuro -> se usa la causal
    dep_usado = np.where(usar_fb, iw, dep)
    assert (dep_usado <= t[:, None]).all(), "FUGA: imputación con información posterior a t"
    yh = np.where(usar_fb, datos.y_fb[r[:, None], iw], datos.y_imp[r[:, None], iw])
    imputado = ~datos.valido[r[:, None], iw]
    s = datos.escala[r]
    hist = np.stack([yh / s[:, None], imputado.astype(float)], axis=-1).astype(np.float32)

    il_c = np.clip(il, 0, None)
    disp = (il >= 0) & datos.valido[r[:, None], il_c]
    lagv = np.where(disp, np.nan_to_num(datos.y_obs[r[:, None], il_c]) / s[:, None], 0.0)
    lag = np.stack([lagv, disp.astype(float)], axis=-1).astype(np.float32)
    if not mu["usar_rezago_anual"]:
        lag[:] = 0.0                                            # sin rezago anual: valor 0 y bandera 0

    mask = datos.valido[r[:, None], np.minimum(io, datos.valido.shape[1] - 1)]
    y = np.where(mask, np.nan_to_num(datos.y_obs[r[:, None], np.minimum(io, datos.valido.shape[1] - 1)]), 0.0)
    keep = mask.any(axis=1)
    sel = np.nonzero(keep)[0]
    return Muestras(hist=hist[sel], hist_cal=datos.cal[iw[sel]], fut_cal=datos.cal[io[sel]], lag=lag[sel],
                    ruta=r[sel], y=y[sel].astype(np.float32), mask=mask[sel], escala=s[sel].astype(np.float32),
                    origen=t[sel])


def todas_las_muestras(datos, particiones=("entrenamiento", "validacion", "prueba", "prueba_fuera_de_tiempo")):
    """Dict {partición: Muestras} (por defecto entrenamiento, validación, prueba y prueba fuera de tiempo)."""
    return {p: construir_muestras(datos, origenes_particion(datos, p), p) for p in particiones}


def aplanar(m, n_rutas=None, incluir_lag=True):
    """Matriz (n, D) con las entradas aplanadas. Con `n_rutas` agrega la ruta en one-hot (modelo lineal);
    sin él, la ruta se pasa aparte (embedding del MLP). Con incluir_lag=False el rezago anual se pasa aparte (el MLP lo
    necesita separado para poder ocultarlo al azar durante el entrenamiento)."""
    n = len(m)
    partes = [m.hist[:, :, 0], m.hist[:, :, 1], m.hist_cal.reshape(n, -1), m.fut_cal.reshape(n, -1)]
    if incluir_lag:
        partes += [m.lag[:, :, 0], m.lag[:, :, 1]]
    if n_rutas is not None:
        oh = np.zeros((n, n_rutas), np.float32)
        oh[np.arange(n), m.ruta] = 1.0
        partes.append(oh)
    return np.concatenate(partes, axis=1).astype(np.float32)


def serie_causal(datos, ruta, t, n):
    """Últimos n días de la serie imputada de una ruta hasta t (inclusive), usando solo información ≤ t."""
    idx = np.arange(t - n + 1, t + 1)
    dep = datos.dep[ruta, idx]
    return np.where(dep > t, datos.y_fb[ruta, idx], datos.y_imp[ruta, idx])


def resumen_enmascarados(datos):
    """DataFrame (ruta, particion, dias_validos, dias_enmascarados): días-objetivo excluidos por anomalía en cada partición."""
    filas = []
    for nombre, (a, b) in datos.particiones.items():
        for i, r in enumerate(datos.rutas):
            filas.append({"ruta": r, "particion": nombre, "dias_validos": int(datos.valido[i, a:b + 1].sum()),
                          "dias_enmascarados": int(datos.enmascarado[i, a:b + 1].sum())})
    return pd.DataFrame(filas)
