"""Análisis descriptivo con hipótesis del Módulo 1 (H1 a H7), con intervalos bootstrap por ruta.

Usa SOLO las particiones de eda.particiones_usadas (entrenamiento, validación y prueba: 2021-2023). No se tocan los datos
2025-2026 para formular ni confirmar hipótesis. Se excluyen los días con periodo_incompleto o dia_sin_registro.

Salidas: resultados/eda_hipotesis.md, resultados/eda_hipotesis_detalle.csv y figuras m1_*.png en figures/.

Uso: python modulo1_demanda/src/eda.py --config modulo1_demanda/configs/datos.yaml
"""
import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.seasonal import MSTL  # noqa: E402

import calendario  # noqa: E402
import comun  # noqa: E402
from describir import md_tabla  # noqa: E402

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
DIAS_C = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
TITULOS_H = {
    "H1": "H1. Día de la semana",
    "H2": "H2. Festivos y puentes",
    "H3": "H3. Semana Santa",
    "H4": "H4. Fin de año",
    "H5": "H5. Vacaciones de mitad de año",
    "H6": "H6. Recuperación pospandemia",
    "H7": "H7. Asimetría ida/vuelta",
}


# ----------------------------------------------------------------------------------------------------------------------
# Utilidades de bootstrap
# ----------------------------------------------------------------------------------------------------------------------
def calc_ic(x, nivel):
    a = (1 - nivel) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def idx_bloques(n, B, L, rng):
    """Índices (B, n) del bootstrap por bloques circulares de longitud L sobre una serie de n datos."""
    nb = int(np.ceil(n / L))
    ini = rng.integers(0, n, (B, nb))
    return ((ini[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :n]) % n


def boot_media_bloques(v, B, L, rng):
    """Medias bootstrap (B,) de un vector, remuestreando bloques circulares de L días."""
    return v[idx_bloques(len(v), B, L, rng)].mean(axis=1)


def boot_media_iid(v, B, rng):
    """Medias bootstrap (B,) remuestreando observaciones (independientes por construcción: eventos o ratios)."""
    return v[rng.integers(0, len(v), (B, len(v)))].mean(axis=1)


def veredicto(lo, hi, modo, umbral=0.0):
    """Veredicto por ruta según el IC. modo: 'pos' (IC > umbral), 'dif' (IC no contiene umbral)."""
    if np.isnan(lo):
        return "datos insuficientes"
    if modo == "pos":
        return "confirmada" if lo > umbral else "no confirmada"
    return "confirmada" if (lo > umbral or hi < umbral) else "no confirmada"


def pct(x, signo=True):
    return "" if x is None or np.isnan(x) else (f"{x * 100:+.1f} %" if signo else f"{x * 100:.1f} %")


# ----------------------------------------------------------------------------------------------------------------------
# Carga de datos
# ----------------------------------------------------------------------------------------------------------------------
def cargar(cfg):
    ec = cfg["eda"]
    proc = comun.dir_salida(cfg, "dir_processed")
    s = pd.read_csv(proc / "m1_series_diarias.csv", parse_dates=["fecha"])
    cal = pd.read_csv(proc / "m1_calendario.csv", parse_dates=["fecha"]).set_index("fecha")
    s = s[s["particion"].isin(ec["particiones_usadas"])]
    ini, fin = s["fecha"].min(), s["fecha"].max()
    idx = pd.date_range(ini, fin, freq="D")
    cal = cal.loc[idx]
    validos = s[~s["periodo_incompleto"] & ~s["dia_sin_registro"] & s["pasajeros"].notna()]
    series, etiquetas, info = {}, {}, {}
    for rid, g in s.groupby("ruta_id"):
        v = validos[validos["ruta_id"] == rid].set_index("fecha")["pasajeros"]
        series[rid] = v.reindex(idx)
        r = g.iloc[0]
        etiquetas[rid] = f"{str(r['nombre_origen']).split(',')[0].title()} → {str(r['nombre_destino']).split(',')[0].title()}"
        info[rid] = (str(r["origen"]), str(r["destino"]))
    orden = sorted(series, key=lambda r: (min(info[r]) + "-" + max(info[r]), r))
    return series, cal, etiquetas, info, orden, idx


# ----------------------------------------------------------------------------------------------------------------------
# Hipótesis
# ----------------------------------------------------------------------------------------------------------------------
def h1(y, cal, B, rng, nivel):
    """Perfil por día de la semana relativo a la media de su semana (solo semanas lunes-domingo completas)."""
    d = pd.DataFrame({"y": y, "ini": y.index - pd.to_timedelta(cal["dia_semana"], unit="D"), "dow": cal["dia_semana"]})
    m = d.pivot_table(index="ini", columns="dow", values="y", aggfunc="first").dropna()
    rel = m.to_numpy() / m.to_numpy().mean(axis=1, keepdims=True)       # (semanas, 7)
    nsem = len(rel)
    prof = rel.mean(axis=0)
    bt = rel[rng.integers(0, nsem, (B, nsem))].mean(axis=1)              # (B, 7)
    ics = [calc_ic(bt[:, k], nivel) for k in range(7)]
    amp = prof.max() - prof.min()
    ic_amp = calc_ic(bt.max(axis=1) - bt.min(axis=1), nivel)
    comb_b = (bt[:, 4] + bt[:, 6]) / 2 - 1
    comb = (prof[4] + prof[6]) / 2 - 1
    ic_comb = calc_ic(comb_b, nivel)
    algun_dia = any(lo > 1 or hi < 1 for lo, hi in ics)
    ambos_altos = ics[4][0] > 1 and ics[6][0] > 1
    return {"n": nsem, "perfil": prof, "ics": ics, "amp": (amp, *ic_amp), "comb": (comb, *ic_comb),
            "dif": algun_dia, "viernes_domingo": ambos_altos}


def controles_mismo_dia(y, cal, e, dow, ventana, excl_fin):
    w = slice(e - pd.Timedelta(days=ventana), e + pd.Timedelta(days=ventana))
    c, v = cal.loc[w], y.loc[w]
    m = (c["dia_semana"] == dow) & ~c["es_festivo"] & ~c["es_puente"] & ~c["vispera_puente"] & ~c["semana_santa"] & v.notna()
    if excl_fin:
        m &= ~c["temporada_fin_de_anio"]
    m &= c.index != e
    return v[m]


def h2(y, cal, ec, B, rng, nivel):
    """Razón evento / media de controles (mismo día de la semana, +-ventana días) para lunes festivos y viernes víspera."""
    out = {}
    for clave, evento, dow in (("lunes_festivo", cal["es_festivo"] & (cal["dia_semana"] == 0), 0),
                               ("viernes_vispera", cal["vispera_puente"], 4)):
        if ec["excluir_fin_anio_en_h2"]:
            evento = evento & ~cal["temporada_fin_de_anio"]
        razones = []
        for e in cal.index[evento]:
            if np.isnan(y.loc[e]):
                continue
            c = controles_mismo_dia(y, cal, e, dow, ec["ventana_control_dias"], ec["excluir_fin_anio_en_h2"])
            if len(c) >= ec["min_controles"]:
                razones.append(y.loc[e] / c.mean())
        razones = np.array(razones)
        if len(razones) < 4:
            out[clave] = (len(razones), np.nan, np.nan, np.nan)
            continue
        lo, hi = calc_ic(boot_media_iid(razones, B, rng) - 1, nivel)
        out[clave] = (len(razones), razones.mean() - 1, lo, hi)
    return out


def h3(y, cal, ec, B, rng, nivel):
    """Razón de cada día de Semana Santa frente a la media del mismo día de la semana en las semanas de control."""
    a, d = ec["semanas_control_antes_semana_santa"], ec["semanas_control_despues_semana_santa"]
    todos, jv, dom = [], [], []
    for anio in sorted(set(y.index.year)):
        p = pd.Timestamp(calendario.pascua(anio))
        ramos = p - pd.Timedelta(days=7)
        ctrl = [x for x in pd.date_range(ramos - pd.Timedelta(days=7 * a), ramos - pd.Timedelta(days=1)).append(
            pd.date_range(p + pd.Timedelta(days=1), p + pd.Timedelta(days=7 * d))) if x in y.index]
        ctrl = pd.DatetimeIndex(ctrl)
        ctrl = ctrl[~cal.loc[ctrl, "es_festivo"].to_numpy() & y.loc[ctrl].notna().to_numpy()]
        for dia in pd.date_range(ramos, p):
            if dia not in y.index or np.isnan(y.loc[dia]):
                continue
            c = y.loc[ctrl[ctrl.day_of_week == dia.day_of_week]]
            if len(c) < ec["min_controles"]:
                continue
            r = y.loc[dia] / c.mean()
            todos.append(r)
            if (p - dia).days in (2, 3):
                jv.append(r)
            if dia == p:
                dom.append(r)
    out = {}
    for clave, v in (("semana_completa", todos), ("jueves_viernes_santo", jv), ("domingo_resurreccion", dom)):
        v = np.array(v)
        if len(v) < 2:
            out[clave] = (len(v), np.nan, np.nan, np.nan)
            continue
        lo, hi = calc_ic(boot_media_iid(v, B, rng) - 1, nivel)
        out[clave] = (len(v), v.mean() - 1, lo, hi)
    return out


def razon_por_anios(y, cal, sel_a, sel_b, anios, ec, B, rng, nivel):
    """Promedio sobre años de (media del grupo A / media del grupo B) - 1, con bootstrap por bloques dentro de cada grupo."""
    puntos, bt_a, detalle = [], [], {}
    for an in anios:
        va, vb = y[sel_a(an)].dropna().to_numpy(), y[sel_b(an)].dropna().to_numpy()
        if len(va) < ec["min_dias_grupo"] or len(vb) < ec["min_dias_grupo"]:
            continue
        bt_a.append(boot_media_bloques(va, B, ec["bloque_dias"], rng) / boot_media_bloques(vb, B, ec["bloque_dias"], rng))
        puntos.append(va.mean() / vb.mean())
        detalle[an] = (len(va), len(vb), va.mean() / vb.mean() - 1)
    if not puntos:
        return {"n": 0, "efecto": np.nan, "lo": np.nan, "hi": np.nan, "detalle": detalle}
    lo, hi = calc_ic(np.mean(bt_a, axis=0) - 1, nivel)
    return {"n": len(puntos), "efecto": float(np.mean(puntos) - 1), "lo": lo, "hi": hi, "detalle": detalle}


def h4(y, cal, ec, B, rng, nivel):
    anios = sorted(set(y.index.year))
    a, m = cal["temporada_fin_de_anio"], cal["mes"]
    anio = pd.Series(y.index.year, index=y.index)
    sel_a = lambda an: a & (((m == 12) & (anio == an)) | ((m == 1) & (anio == an + 1)))  # noqa: E731
    sel_b = lambda an: (m == ec["mes_control_fin_anio"]) & (anio == an)  # noqa: E731
    return razon_por_anios(y, cal, sel_a, sel_b, anios, ec, B, rng, nivel)


def h5(y, cal, ec, B, rng, nivel):
    anios = sorted(set(y.index.year))
    anio = pd.Series(y.index.year, index=y.index)
    sel_a = lambda an: cal["vacaciones_escolares_mitad_anio"] & (anio == an)  # noqa: E731
    sel_b = lambda an: (cal["mes"] == ec["mes_control_vacaciones"]) & (anio == an)  # noqa: E731
    return razon_por_anios(y, cal, sel_a, sel_b, anios, ec, B, rng, nivel)


def h6(y, cal, ec, B, rng, nivel):
    """Media anual con meses comunes a todos los años (evita sesgo de composición) y pendiente de la media móvil anual."""
    anios = sorted(set(y.index.year))
    ym = pd.DataFrame({"y": y, "anio": y.index.year, "mes": cal["mes"]}).dropna()
    cnt = ym.groupby(["anio", "mes"])["y"].count().unstack(0)
    comunes = [mes for mes in cnt.index if all(cnt.loc[mes].get(an, 0) >= ec["min_dias_mes"] for an in anios)]
    puntos, bts = {}, {}
    for an in anios:
        mm, bm = [], []
        for mes in comunes:
            v = ym[(ym["anio"] == an) & (ym["mes"] == mes)]["y"].to_numpy()
            mm.append(v.mean())
            bm.append(boot_media_bloques(v, B, ec["bloque_dias"], rng))
        puntos[an], bts[an] = float(np.mean(mm)), np.mean(bm, axis=0)
    ma = y.rolling(ec["ventana_media_movil_anual"], min_periods=ec["min_periodos_media_movil"]).mean()
    mav = ma.dropna()
    t = (mav.index - mav.index[0]).days.to_numpy() / 365.25
    pend = float(np.polyfit(t, mav.to_numpy(), 1)[0] / mav.mean()) if len(mav) > 30 else np.nan  # fracción por año
    a0, a1, a2 = anios[0], anios[1], anios[-1]
    ef = lambda b, a: (puntos[b] / puntos[a] - 1, *calc_ic(bts[b] / bts[a] - 1, nivel))  # noqa: E731
    return {"anios": puntos, "meses_comunes": comunes, "ef_ultimo": ef(a2, a0), "ef_medio": ef(a1, a0), "pend": pend,
            "ma": ma, "anio_ref": a0, "anio_ult": a2, "anio_med": a1}


def h7(series, info, ec, orden, B, rng, nivel):
    """Asimetría entre sentidos de un mismo par: log(media sentido A / media sentido B) en días con dato en ambos.

    Sentido A = el que sale del municipio de menor código DIVIPOLA del par (convención sin supuestos sobre tamaño de ciudad).
    Confirmada si el IC bootstrap del log-cociente excluye 0; el signo indica qué sentido es mayor.
    """
    pares = {}
    for rid in orden:
        pares.setdefault("-".join(sorted(info[rid])), []).append(rid)
    out = {}
    for par, rutas in pares.items():
        menor = min(par.split("-"))
        a = [r for r in rutas if info[r][0] == menor]
        b = [r for r in rutas if info[r][0] != menor]
        if len(a) != 1 or len(b) != 1:
            out[par] = None
            continue
        d = pd.concat([series[a[0]], series[b[0]]], axis=1, keys=["a", "b"]).dropna()
        va, vb = d["a"].to_numpy(), d["b"].to_numpy()
        ib = idx_bloques(len(d), B, ec["bloque_dias"], rng)
        lo, hi = calc_ic(np.log(va[ib].mean(axis=1) / vb[ib].mean(axis=1)), nivel)
        lg = float(np.log(va.mean() / vb.mean()))
        out[par] = {"n": len(d), "log": lg, "lo": lo, "hi": hi, "a": a[0], "b": b[0],
                    "mayor": a[0] if lg > 0 else b[0]}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------------------------------------------------
def guardar(fig, ruta, dpi):
    fig.savefig(ruta, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def cuadricula(orden, etiquetas, nrows=2, ncols=5, figsize=(20, 7.5), **kw):
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, **kw)
    axs = np.atleast_2d(axs)
    return fig, axs.ravel()


def fig_perfil(res1, orden, etq, ruta, dpi):
    fig, axs = cuadricula(orden, etq, sharey=True)
    for ax, rid in zip(axs, orden):
        r = res1[rid]
        ics = np.array(r["ics"])
        ax.bar(range(7), r["perfil"], color=["#4c72b0"] * 4 + ["#dd8452", "#8c8c8c", "#dd8452"])
        ax.errorbar(range(7), r["perfil"], yerr=[r["perfil"] - ics[:, 0], ics[:, 1] - r["perfil"]], fmt="none", ecolor="k", capsize=2)
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(7), DIAS_C, fontsize=8)
        ax.set_title(etq[rid], fontsize=10)
    for ax in axs[::5]:
        ax.set_ylabel("Demanda / media de la semana")
    fig.suptitle("Perfil por día de la semana relativo a la media semanal (barras de error: IC bootstrap 95 %; "
                 "naranja = viernes y domingo)", fontsize=12)
    guardar(fig, ruta, dpi)


def dibujar_efectos(ax, filas, orden, etq, series_def, titulo, xlabel, ref=0.0):
    """Gráfico de puntos con intervalos horizontales por ruta; series_def = [(clave, etiqueta, color)]."""
    ypos = np.arange(len(orden))[::-1]
    k = len(series_def)
    for j, (clave, nombre, color) in enumerate(series_def):
        off = (j - (k - 1) / 2) * 0.25
        for yp, rid in zip(ypos, orden):
            f = filas.get((clave, rid))
            if f is None or np.isnan(f[1]):
                continue
            ax.errorbar(f[1] * 100, yp + off, xerr=[[(f[1] - f[2]) * 100], [(f[3] - f[1]) * 100]], fmt="o", color=color,
                        capsize=2, label=nombre if yp == ypos[0] else None)
    ax.axvline(ref, color="k", lw=0.8, ls="--")
    ax.set_yticks(ypos, [etq[r] for r in orden])
    ax.set_xlabel(xlabel)
    ax.set_title(titulo)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8)


def fig_festivos(res2, orden, etq, ruta, dpi):
    filas = {(c, rid): res2[rid][c] for rid in orden for c in ("lunes_festivo", "viernes_vispera")}
    filas = {k: (v[0], v[1], v[2], v[3]) for k, v in filas.items()}
    fig, ax = plt.subplots(figsize=(9, 6))
    dibujar_efectos(ax, {k: v for k, v in filas.items()}, orden, etq,
                    [("lunes_festivo", "Lunes festivo (regreso de puente)", "#c44e52"),
                     ("viernes_vispera", "Viernes víspera de puente", "#4c72b0")],
                    "Efecto de festivos y puentes frente a días normales (mismo día, ±30 días)",
                    "Diferencia relativa de pasajeros (%) con IC bootstrap 95 %")
    guardar(fig, ruta, dpi)


def fig_semana_santa(res3, orden, etq, y, cal, rid_desc, ruta, dpi):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.1]})
    filas = {(c, rid): res3[rid][c][1:] for rid in orden for c in res3[rid]}
    filas = {k: (0, *v) for k, v in filas.items()}
    dibujar_efectos(a1, filas, orden, etq,
                    [("semana_completa", "Semana Santa completa", "#4c72b0"),
                     ("jueves_viernes_santo", "Jueves y Viernes Santo", "#c44e52"),
                     ("domingo_resurreccion", "Domingo de Resurrección", "#55a868")],
                    "Efecto de Semana Santa frente a las semanas de control (mismo día de la semana)",
                    "Diferencia relativa de pasajeros (%) con IC bootstrap 95 %")
    for an in sorted(set(y.index.year)):
        p = pd.Timestamp(calendario.pascua(an))
        w = y.loc[p - pd.Timedelta(days=21): p + pd.Timedelta(days=14)]
        ref = w.mean()
        a2.plot((w.index - p).days, w / ref, marker=".", label=f"{an} (Pascua {p:%d-%m})")
    a2.axvspan(-3.5, -1.5, color="grey", alpha=0.2, label="Jueves y Viernes Santo")
    a2.axvline(0, color="k", ls="--", lw=0.8)
    a2.set_xlabel("Días respecto al Domingo de Resurrección")
    a2.set_ylabel("Pasajeros / media de la ventana")
    a2.set_title(f"Ruta {etq[rid_desc]}: demanda diaria alrededor de la Semana Santa")
    a2.legend(fontsize=8)
    guardar(fig, ruta, dpi)


def fig_perfil_anual(series, orden, etq, ventana, ruta, dpi):
    fig, axs = cuadricula(orden, etq, sharex=True)
    for ax, rid in zip(axs, orden):
        y = series[rid].rolling(ventana, center=True, min_periods=max(2, ventana // 2)).mean()
        for an in sorted(set(y.index.year)):
            w = y[y.index.year == an]
            ax.plot(w.index.day_of_year, w.to_numpy(), lw=1, label=str(an))
        ax.set_title(etq[rid], fontsize=10)
        ax.set_xlabel("Día del año", fontsize=8)
    axs[0].legend(fontsize=8)
    for ax in axs[::5]:
        ax.set_ylabel("Pasajeros por día")
    fig.suptitle(f"Perfil anual de la demanda por día del año (media móvil centrada de {ventana} días; "
                 "los huecos son días sin dato válido)", fontsize=12)
    guardar(fig, ruta, dpi)


def fig_tendencia(res6, orden, etq, ruta, dpi):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6))
    anios = sorted(res6[orden[0]]["anios"])
    w = 0.8 / len(orden)
    for k, rid in enumerate(orden):
        base = res6[rid]["anios"][anios[0]]
        a1.bar(np.arange(len(anios)) + k * w, [res6[rid]["anios"][a] / base * 100 for a in anios], w, label=etq[rid])
    a1.axhline(100, color="k", lw=0.8, ls="--")
    a1.set_xticks(np.arange(len(anios)) + 0.4 - w / 2, anios)
    a1.set_ylabel(f"Media anual (índice, {anios[0]} = 100; meses comunes)")
    a1.set_title("Media anual de pasajeros por ruta")
    for rid in orden:
        ma = res6[rid]["ma"].dropna()
        a2.plot(ma.index, ma / ma.iloc[0] * 100, label=etq[rid], lw=1.2)
    a2.axhline(100, color="k", lw=0.8, ls="--")
    a2.set_ylabel("Media móvil de 365 días (índice, primer valor = 100)")
    a2.set_title("Media móvil de 365 días")
    a2.legend(fontsize=7, ncol=2)
    guardar(fig, ruta, dpi)


def descomponer(y, periodos):
    """MSTL con interpolación lineal de los huecos; devuelve (resultado, nº de días interpolados)."""
    n_int = int(y.isna().sum())
    yy = y.interpolate(limit_direction="both").astype(float)
    yy.index = pd.DatetimeIndex(yy.index, freq="D")
    return MSTL(yy, periods=tuple(periodos)).fit(), n_int


def fig_descomposicion(y, titulo_ruta, periodos, ruta, dpi):
    res, n_int = descomponer(y, periodos)
    comp = [("Observado", res.observed), ("Tendencia", res.trend)]
    seas = res.seasonal
    comp += [(f"Estacionalidad (periodo {p})", seas[c]) for p, c in zip(periodos, seas.columns)]
    comp += [("Residuo", res.resid)]
    fig, axs = plt.subplots(len(comp), 1, figsize=(13, 2 * len(comp)), sharex=True)
    for ax, (nom, s) in zip(axs, comp):
        ax.plot(s.index, s.to_numpy(), lw=0.8)
        ax.set_ylabel(nom, fontsize=8)
        ax.grid(alpha=0.3)
    nota = (f"{n_int} días sin dato válido interpolados linealmente solo para esta descomposición" if n_int
            else "sin días interpolados")
    fig.suptitle(f"Descomposición MSTL (periodos {', '.join(map(str, periodos))}) de la ruta {titulo_ruta}, "
                 f"{y.index.min():%Y}-{y.index.max():%Y}\n({nota})", fontsize=11)
    guardar(fig, ruta, dpi)
    return n_int


def fig_asimetria(res7, etq, ruta, dpi):
    pares = [p for p in res7 if res7[p]]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(pares))
    r = np.array([res7[p]["log"] for p in pares])
    lo = np.array([res7[p]["lo"] for p in pares])
    hi = np.array([res7[p]["hi"] for p in pares])
    ax.bar(x, r, color="#4c72b0")
    ax.errorbar(x, r, yerr=[r - lo, hi - r], fmt="none", ecolor="k", capsize=4)
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.set_xticks(x, [f"{etq[res7[p]['a']]}\nvs\n{etq[res7[p]['b']]}" for p in pares], fontsize=7)
    ax.set_ylabel("log(pasajeros sentido A / sentido B)")
    ax.set_title("Asimetría entre sentidos de un par (A = sale del municipio de menor código DIVIPOLA; "
                 "IC bootstrap 95 %; días con dato en ambos)")
    guardar(fig, ruta, dpi)


# ----------------------------------------------------------------------------------------------------------------------
# Tablas y texto
# ----------------------------------------------------------------------------------------------------------------------
def fila(h, sub, rid, etq_r, n, ef, lo, hi, ver, modo="pct"):
    return {"hipotesis": h, "subefecto": sub, "ruta_id": rid, "ruta": etq_r, "n": n, "efecto": ef, "ic_inf": lo,
            "ic_sup": hi, "veredicto": ver, "unidad": modo}


def fmt_ef(r):
    if np.isnan(r["efecto"]):
        return "—"
    if r["unidad"] == "log":
        return f"{r['efecto']:+.2f} [{r['ic_inf']:+.2f}; {r['ic_sup']:+.2f}] (cociente {np.exp(r['efecto']):.2f})"
    return f"{pct(r['efecto'])} [{pct(r['ic_inf'])}; {pct(r['ic_sup'])}]"


def agregar_veredictos(df):
    """Veredicto por (hipótesis, subefecto): confirmada si todas las rutas, no confirmada si ninguna, mixta en otro caso."""
    out = []
    for (h, sub), g in df.groupby(["hipotesis", "subefecto"], sort=False):
        g = g[g["veredicto"] != "datos insuficientes"]
        n, k = len(g), int((g["veredicto"] == "confirmada").sum())
        ver = "datos insuficientes" if n == 0 else "confirmada" if k == n else "no confirmada" if k == 0 else "mixta"
        mu = "log" if (n and g["unidad"].iloc[0] == "log") else "pct"
        fm = (lambda x: f"{x:+.2f}") if mu == "log" else (lambda x: pct(x))  # noqa: E731
        sig = g[g["veredicto"] == "confirmada"]
        pos = int((sig["efecto"] > 0).sum())
        out.append({"hipotesis": h, "subefecto": sub, "rutas": n, "confirmada_en": k, "con_efecto_positivo": pos,
                    "con_efecto_negativo": k - pos,
                    "efecto_mediano": fm(g["efecto"].median()) if n else "—",
                    "rango": f"{fm(g['efecto'].min())} a {fm(g['efecto'].max())}" if n else "—", "veredicto": ver})
    return pd.DataFrame(out)


def texto_conclusiones(agg, res6, etq, res7, orden):
    """Párrafos generados a partir de los números (sin cifras escritas a mano)."""
    L = []
    for _, r in agg.iterrows():
        est = f"{r['confirmada_en']} de {r['rutas']} rutas con IC que lo respalda"
        if r["hipotesis"] == "H7":
            sentido = (f"entre los confirmados, el sentido A es mayor en {r['con_efecto_positivo']} y el B en "
                       f"{r['con_efecto_negativo']}")
        else:
            sentido = f"entre las confirmadas, {r['con_efecto_positivo']} con efecto positivo y {r['con_efecto_negativo']} negativo"
        L.append(f"- **{r['hipotesis']} — {r['subefecto']}**: veredicto **{r['veredicto']}** ({est}; {sentido}). "
                 f"Efecto mediano entre rutas: {r['efecto_mediano']} (rango {r['rango']}).")
    L.append("")
    sl = [(etq[rid], res6[rid]["pend"]) for rid in orden]
    pos = [e for e, p in sl if p > 0]
    L.append(f"Pendiente de la media móvil de 365 días: positiva en {len(pos)} de {len(sl)} rutas "
             f"({'; '.join(f'{e} {p * 100:+.1f} %/año' for e, p in sl)}).")
    L.append("")
    L.append("Asimetría por par en H7 (log del cociente A/B; sentido mayor): " + "; ".join(
        f"{etq[v['a']]} / {etq[v['b']]} = {v['log']:+.2f} [{v['lo']:+.2f}; {v['hi']:+.2f}] (cociente {np.exp(v['log']):.2f}; "
        f"mayor: {etq[v['mayor']]}; n = {v['n']} días)" for v in res7.values() if v) + ".")
    return "\n".join(L)


def escribir_md(ruta, ec, df, agg, res1, res4, res5, res6, res7, etq, orden, desc, n_int, rango):
    nivel = int(ec["nivel_ic"] * 100)
    t = []
    t.append("# Análisis descriptivo con hipótesis — Módulo 1\n")
    t.append(f"Datos usados: particiones {', '.join(ec['particiones_usadas'])} ({rango}). **No se usaron 2025-2026** ni 2024 "
             "para formular ni confirmar hipótesis. Se excluyen los días con `periodo_incompleto` o `dia_sin_registro`. "
             "Variable: pasajeros por ruta y día (tipo de despacho de la config de datos).\n")
    t.append("## Método\n")
    t.append(f"- Intervalos bootstrap percentil al {nivel} % con {ec['n_bootstrap']} remuestreos y semilla {ec['semilla']} "
             "(todos los parámetros están en la sección `eda` de `configs/datos.yaml`).\n"
             f"- H1: remuestreo de semanas completas (lunes a domingo). H4, H5, H6 y H7: bootstrap por bloques circulares de "
             f"{ec['bloque_dias']} días (respeta la autocorrelación semanal). H2 y H3: remuestreo de eventos o de razones por día "
             "(pocos eventos: los IC son orientativos).\n"
             "- Una hipótesis se declara **confirmada en una ruta** si el IC cumple el criterio indicado; a nivel de hipótesis "
             "es **confirmada** si lo está en todas las rutas, **no confirmada** si en ninguna y **mixta** en otro caso.\n"
             "- Se prueban muchas hipótesis y rutas sin corrección por comparaciones múltiples; los veredictos son descriptivos.\n")
    t.append("## Hipótesis (formuladas antes de ver los resultados)\n")
    t.append("| Id | Enunciado | Medida de efecto por ruta | Criterio de confirmación en una ruta |\n|---|---|---|---|")
    t.append("| H1a | La demanda difiere sistemáticamente entre días de la semana. | Perfil = demanda del día / media de su semana; amplitud (máx − mín). | El IC del perfil de al menos un día excluye 1. |")
    t.append("| H1b | Viernes y domingo son los días más altos. | Promedio de (perfil viernes, perfil domingo) − 1. | Los IC del perfil de viernes y de domingo están por encima de 1. |")
    t.append(f"| H2a | Los lunes festivos (regreso de puente) tienen más demanda que lunes normales del mismo mes ±1. | Media de demanda del evento / media de controles (mismo día de la semana, ±{ec['ventana_control_dias']} días) − 1. | IC > 0. |")
    t.append("| H2b | Los viernes víspera de puente tienen más demanda que viernes normales. | Igual que H2a. | IC > 0. |")
    t.append(f"| H3 | La Semana Santa difiere de las semanas alrededor ({ec['semanas_control_antes_semana_santa']} antes y {ec['semanas_control_despues_semana_santa']} después), con efecto por día (Jueves y Viernes Santo vs domingo de Resurrección). | Razón de cada día frente a la media del mismo día de la semana en las semanas de control − 1. | IC no contiene 0 (cualquier signo). |")
    t.append("| H4 | Del 15 de diciembre al 15 de enero la demanda difiere de la de noviembre. | Promedio por año de (media de temporada / media de noviembre) − 1. | IC no contiene 0. |")
    t.append("| H5 | En vacaciones escolares de mitad de año la demanda difiere de la de mayo. | Igual que H4 con el rango de vacaciones (supuesto de la config) y mayo. | IC no contiene 0. |")
    t.append("| H6 | La demanda crece de 2021 a 2023 (recuperación pospandemia). | Cambio relativo de la media anual 2023 vs 2021 (meses comunes) y pendiente de la media móvil de 365 días. | IC del cambio > 0 y pendiente > 0. |")
    t.append("| H7 | Existe asimetría entre los dos sentidos de un mismo par. | log(media de pasajeros del sentido A / sentido B) en días con dato en ambos; A = sentido que sale del municipio de menor código DIVIPOLA. | IC del log-cociente no contiene 0 (el signo dice qué sentido es mayor). |\n")
    t.append("## Resumen por hipótesis\n")
    t.append(md_tabla(agg.rename(columns={
        "hipotesis": "Hipótesis", "subefecto": "Efecto", "rutas": "Rutas", "confirmada_en": "Confirmada en",
        "con_efecto_positivo": "De ellas, positivo", "con_efecto_negativo": "De ellas, negativo",
        "efecto_mediano": "Mediana", "rango": "Rango", "veredicto": "Veredicto"})) + "\n")
    t.append("## Resultados por ruta (efecto [IC 95 %])\n")
    for h in TITULOS_H:
        d = df[df["hipotesis"] == h]
        t.append(f"### {TITULOS_H[h]}\n")
        piv = []
        for rid in d["ruta_id"].unique():
            fila_t = {"Ruta": d[d["ruta_id"] == rid]["ruta"].iloc[0]}
            for _, r in d[d["ruta_id"] == rid].iterrows():
                fila_t[r["subefecto"]] = f"{fmt_ef(r)} — {r['veredicto']} (n={r['n']})"
            piv.append(fila_t)
        t.append(md_tabla(pd.DataFrame(piv).fillna("—")) + "\n")
    t.append("### Detalle H1: perfil por día (demanda / media semanal)\n")
    t.append(md_tabla(pd.DataFrame([{"Ruta": etq[rid], **{DIAS_C[k]: f"{res1[rid]['perfil'][k]:.2f}" for k in range(7)},
                                    "Semanas": res1[rid]["n"]} for rid in orden])) + "\n")
    t.append("### Detalle H4 y H5 por año (efecto puntual; días del grupo A / días del grupo B)\n")
    filas = []
    for nombre, res in (("H4", res4), ("H5", res5)):
        for rid in orden:
            for an, (na, nb, e) in res[rid]["detalle"].items():
                filas.append({"Hipótesis": nombre, "Ruta": etq[rid], "Año": an, "Efecto": pct(e), "Días A/B": f"{na}/{nb}"})
    t.append(md_tabla(pd.DataFrame(filas)) + "\n")
    t.append("### Detalle H6: media anual (meses comunes) y pendiente\n")
    filas = []
    for rid in orden:
        r = res6[rid]
        filas.append({"Ruta": etq[rid], **{f"Media {a}": f"{v:,.0f}".replace(",", ".") for a, v in r["anios"].items()},
                      "Pendiente MA365 (%/año)": f"{r['pend'] * 100:+.1f}"})
    t.append(md_tabla(pd.DataFrame(filas)) + "\n")
    t.append(f"Meses comunes a todos los años (con al menos {ec['min_dias_mes']} días válidos): "
             f"{', '.join(map(str, res6[orden[0]]['meses_comunes']))}.\n")
    t.append("## Conclusiones (generadas a partir de los resultados)\n")
    t.append(desc + "\n")
    t.append("## Limitaciones y confusores\n")
    t.append("- **2021 es atípico**: la serie empieza durante la pandemia y mayo de 2021 aparece con reporte incompleto en la fuente "
             "(coincide con el paro nacional de ese mes, que es un confusor posible; no se afirma como causa). Esos días se excluyen, "
             "por lo que H5 pierde el año 2021 (no hay mayo de control) y H6 usa solo los meses comunes a los tres años.\n"
             "- **Villavicencio → Bogotá (50001-11001), marzo de 2022**: la serie cae a casi cero entre el 13 y el 28 de marzo de 2022 (días 72 a 87 del año): el 13 de marzo hay 488 pasajeros (el 71 % de los despachos con cero pasajeros), del 14 al 28 de marzo los pasajeros diarios van de 0 a 32 (excepto los días sin registro, 17, 18, 19 y 21 de marzo) con entre 102 y 216 despachos diarios (salvo el 20, con 1) y 84 a 100 % de ellos con cero pasajeros, y el 29 de marzo se recupera (624 pasajeros; 1 228 el 30). El sentido contrario (11001-50001) es normal esos días (por ejemplo 882 a 1 379 pasajeros diarios), y otras rutas tampoco muestran caída. Como los despachos se siguen reportando con valores normales, lo más plausible es una falla de reporte de pasajeros en la fuente y no una caída de la demanda, pero **no hay evidencia en los datos para afirmarlo**: es una hipótesis por verificar (alternativas: cierre de la vía Bogotá–Villavicencio o suspensión del servicio, para las que no se cargó ninguna fuente). En las columnas de calidad solo `flag_prop_cero_alta` marca esos días; `flag_atipico` no marca ninguno y `periodo_incompleto` es falso, así que **siguen entrando como objetivo válido en el entrenamiento** (y bajan la escala por ruta del modelado) mientras no se decida excluirlos. Algo similar, con menos días, ocurre en otras rutas (días con más del 90 % de despachos con cero pasajeros: 11001-25307, 15238-15759, 15759-15238, 25307-11001 y 11001-50001).\n"
             "- **Pocos eventos**: Semana Santa tiene 3 ocurrencias (2021-2023) y los festivos unas decenas; los IC de H2 y H3 "
             "no reflejan la incertidumbre entre años y son orientativos.\n"
             "- **Fin de año 2023**: enero de 2024 no está en la fuente, así que la temporada 2023-24 solo cuenta con diciembre. "
             "Enero de 2021 no tiene noviembre de 2020 de comparación y no se usa.\n"
             "- **Vacaciones de mitad de año**: el rango es un supuesto aproximado de la config (TODO: verificar por Secretaría "
             "de Educación); el resultado de H5 depende de ese rango.\n"
             "- **H7 y reporte de terminales**: el cociente puede ser un artefacto de cómo reportan las terminales (la variable cuenta "
             "pasajeros despachados desde las terminales de origen de cada municipio; si una terminal grande registra más despachos "
             "propios, o parte de los pasajeros se reporta como tránsito o en otra empresa, el sentido queda sobre o subestimado), y "
             "no necesariamente de una mayor demanda real en un sentido.\n"
             "- Los efectos son asociaciones descriptivas: no controlan simultáneamente por tendencia, clima ni orden público.\n")
    t.append("## Figuras\n")
    t.append(f"`figures/m1_perfil_dia_semana.png` (H1), `m1_efecto_festivos.png` (H2), `m1_semana_santa.png` (H3), "
             f"`m1_perfil_anual.png` (H4, H5), `m1_tendencia_anual.png` (H6), `m1_asimetria_ida_vuelta.png` (H7) y "
             f"`m1_descomposicion.png` (MSTL de la ruta {desc_ruta_nombre(etq, ec)}; {n_int} días interpolados solo para esa figura).\n")
    ruta.write_text("\n".join(t), encoding="utf-8")


def desc_ruta_nombre(etq, ec):
    return etq[ec["ruta_descomposicion"]]


# ----------------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="ruta a datos.yaml")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = comun.cargar_config(a.config)
    ec = cfg["eda"]
    B, nivel, dpi = int(ec["n_bootstrap"]), float(ec["nivel_ic"]), int(ec["dpi"])
    rng = np.random.default_rng(int(ec["semilla"]))
    series, cal, etq, info, orden, idx = cargar(cfg)
    if ec["ruta_descomposicion"] not in series:
        raise KeyError(f"ruta_descomposicion {ec['ruta_descomposicion']} no está entre las series: {list(series)}")

    res1, res2, res3, res4, res5, res6 = {}, {}, {}, {}, {}, {}
    for rid in orden:
        y = series[rid]
        res1[rid] = h1(y, cal, B, rng, nivel)
        res2[rid] = h2(y, cal, ec, B, rng, nivel)
        res3[rid] = h3(y, cal, ec, B, rng, nivel)
        res4[rid] = h4(y, cal, ec, B, rng, nivel)
        res5[rid] = h5(y, cal, ec, B, rng, nivel)
        res6[rid] = h6(y, cal, ec, B, rng, nivel)
        print(f"  {rid}: hipótesis H1-H6 calculadas", flush=True)
    res7 = h7(series, info, ec, orden, B, rng, nivel)

    filas = []
    for rid in orden:
        e = etq[rid]
        r = res1[rid]
        v = "confirmada" if r["dif"] else "no confirmada"
        filas.append(fila("H1", "H1a: difiere entre días (amplitud del perfil)", rid, e, r["n"], *r["amp"], v))
        v = "confirmada" if r["viernes_domingo"] else "no confirmada"
        filas.append(fila("H1", "H1b: viernes y domingo más altos", rid, e, r["n"], *r["comb"], v))
        for clave, nom, in (("lunes_festivo", "H2a: lunes festivo"), ("viernes_vispera", "H2b: viernes víspera de puente")):
            n, ef, lo, hi = res2[rid][clave]
            filas.append(fila("H2", nom, rid, e, n, ef, lo, hi, veredicto(lo, hi, "pos")))
        for clave, nom in (("semana_completa", "Semana Santa completa"), ("jueves_viernes_santo", "Jueves y Viernes Santo"),
                           ("domingo_resurreccion", "Domingo de Resurrección")):
            n, ef, lo, hi = res3[rid][clave]
            filas.append(fila("H3", nom, rid, e, n, ef, lo, hi, veredicto(lo, hi, "dif")))
        for h, res, nom in (("H4", res4, "Temporada 15-dic a 15-ene vs noviembre"), ("H5", res5, "Vacaciones de mitad de año vs mayo")):
            r = res[rid]
            filas.append(fila(h, nom, rid, e, r["n"], r["efecto"], r["lo"], r["hi"], veredicto(r["lo"], r["hi"], "dif")))
        r = res6[rid]
        ef, lo, hi = r["ef_ultimo"]
        ver = "confirmada" if (lo > 0 and r["pend"] > 0) else "no confirmada"
        filas.append(fila("H6", f"Media anual {r['anio_ult']} vs {r['anio_ref']} (y pendiente MA365 > 0)", rid, e, len(r["anios"]), ef, lo, hi, ver))
        ef, lo, hi = r["ef_medio"]
        filas.append(fila("H6", f"Media anual {r['anio_med']} vs {r['anio_ref']}", rid, e, len(r["anios"]), ef, lo, hi, veredicto(lo, hi, "pos")))
    for par, r in res7.items():
        if r:
            filas.append(fila("H7", "log(sentido A / sentido B)", r["a"], f"{etq[r['a']]} vs {etq[r['b']]}", r["n"],
                              r["log"], r["lo"], r["hi"], veredicto(r["lo"], r["hi"], "dif"), "log"))
    df = pd.DataFrame(filas)
    agg = agregar_veredictos(df)

    # Figuras
    fig_dir = comun.dir_salida(cfg, "dir_figuras")
    rid_d = ec["ruta_descomposicion"]
    fig_perfil(res1, orden, etq, fig_dir / "m1_perfil_dia_semana.png", dpi)
    fig_festivos(res2, orden, etq, fig_dir / "m1_efecto_festivos.png", dpi)
    fig_semana_santa(res3, orden, etq, series[rid_d], cal, rid_d, fig_dir / "m1_semana_santa.png", dpi)
    fig_perfil_anual(series, orden, etq, int(ec["suavizado_perfil_anual_dias"]), fig_dir / "m1_perfil_anual.png", dpi)
    fig_tendencia(res6, orden, etq, fig_dir / "m1_tendencia_anual.png", dpi)
    n_int = fig_descomposicion(series[rid_d], etq[rid_d], ec["periodos_mstl"], fig_dir / "m1_descomposicion.png", dpi)
    fig_asimetria(res7, etq, fig_dir / "m1_asimetria_ida_vuelta.png", dpi)

    res_dir = comun.dir_salida(cfg, "dir_resultados")
    df.to_csv(res_dir / "eda_hipotesis_detalle.csv", index=False, encoding="utf-8")
    desc = texto_conclusiones(agg, res6, etq, res7, orden)
    rango = f"{idx.min():%Y-%m-%d} a {idx.max():%Y-%m-%d}"
    escribir_md(res_dir / "eda_hipotesis.md", ec, df, agg, res1, res4, res5, res6, res7, etq, orden, desc, n_int, rango)
    print(f"Escrito {res_dir / 'eda_hipotesis.md'} y 7 figuras en {fig_dir}")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
