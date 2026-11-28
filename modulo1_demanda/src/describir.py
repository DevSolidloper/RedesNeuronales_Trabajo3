"""Reporte descriptivo básico del Módulo 1: resumen_datos.md y figuras de series y días anómalos.

Uso: python modulo1_demanda/src/describir.py --config modulo1_demanda/configs/datos.yaml
"""
import argparse
import re
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import comun  # noqa: E402

FLAGS = [("flag_cero_pasajeros", "Ruta-día sin pasajeros (despachos > 0 y pasajeros = 0)"),
         ("flag_prop_cero_alta", "Proporción alta de despachos con cero pasajeros"),
         ("flag_ocupacion_imposible", "Ocupación imposible (pasajeros/despachos sobre el umbral)"),
         ("flag_atipico", "Valor atípico (puntaje robusto sobre el umbral)")]


def norm(t):
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().upper()
    return re.sub(r"\s+", " ", t).strip()


def md_tabla(df):
    f = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    f += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(f)


def fmt(x):
    return f"{x:,.0f}".replace(",", ".")


def etiqueta(r):
    return f"{r['nombre_origen']} → {r['nombre_destino']}"


def tabla_rutas(s):
    filas = []
    for rid, g in s.groupby("ruta_id", sort=False):
        con = g[~g["dia_sin_registro"]]
        filas.append({
            "Ruta": f"{rid} ({etiqueta(g.iloc[0])})", "Días": len(g),
            "% días en meses incompletos": f"{100 * g['periodo_incompleto'].mean():.1f}",
            "% días sin registro en meses completos": f"{100 * g.loc[~g['periodo_incompleto'], 'dia_sin_registro'].mean():.1f}",
            "Pasajeros totales": fmt(g["pasajeros"].sum()),
            "Media diaria (días con registro)": f"{con['pasajeros'].mean():,.1f}".replace(",", " "),
            "Días ruta-día en cero": int(g["flag_cero_pasajeros"].sum()),
            "Días con prop. de despachos en cero alta": int(g["flag_prop_cero_alta"].sum()),
            "Días con ocupación imposible": int(g["flag_ocupacion_imposible"].sum()),
            "Días atípicos": int(g["flag_atipico"].sum())})
    return pd.DataFrame(filas)


def tabla_prop_cero(s):
    filas = []
    for rid, g in s[~s["periodo_incompleto"]].groupby("ruta_id", sort=False):
        p = g["prop_despachos_cero"].dropna()
        filas.append({"Ruta": rid, "Días con despachos": len(p), "Mediana": f"{p.median():.3f}",
                      "P90": f"{p.quantile(0.9):.3f}", "Días prop. > umbral": int(g["flag_prop_cero_alta"].sum()),
                      "Días ruta-día en cero": int(g["flag_cero_pasajeros"].sum())})
    return pd.DataFrame(filas)


def tabla_ocupacion(s):
    filas = []
    for rid, g in s[~s["periodo_incompleto"]].groupby("ruta_id", sort=False):
        o = (g["pasajeros"] / g["despachos"].where(g["despachos"] > 0)).dropna()
        filas.append({"Ruta": rid, "Días": len(o), "P50": f"{o.quantile(0.5):.1f}", "P99": f"{o.quantile(0.99):.1f}",
                      "Máximo": f"{o.max():.1f}"})
    return pd.DataFrame(filas)


def tabla_particion(s):
    filas = []
    for rid, g in s.groupby("ruta_id", sort=False):
        for n in comun.ORDEN_PARTICIONES + ["sin_uso"]:
            h = g[g["particion"] == n]
            if h.empty:
                continue
            c = h[~h["periodo_incompleto"]]
            filas.append({"Ruta": rid, "Partición": n, "Días": len(h),
                          "% sin registro (meses completos)": f"{100 * c['dia_sin_registro'].mean():.1f}" if len(c) else "n/d",
                          "Media diaria de pasajeros": f"{c['pasajeros'].mean():,.1f}".replace(",", " ") if c["pasajeros"].notna().any() else "n/d"})
    return pd.DataFrame(filas)


def tabla_part_def(per, cfg):
    f = [(n, a.date(), b.date()) for n, a, b in comun.particiones_resueltas(cfg, per["fecha_fin"])]
    return pd.DataFrame(f, columns=["Partición", "Inicio", "Fin"])


def grupos_meses(meses):
    """Agrupa meses AAAA-MM consecutivos en rangos (inicio, fin) de fechas."""
    out, ini, prev = [], None, None
    for m in sorted(meses):
        p = pd.Period(m, "M")
        if ini is not None and p == prev + 1:
            prev = p
            continue
        if ini is not None:
            out.append((ini, prev))
        ini = prev = p
    if ini is not None:
        out.append((ini, prev))
    return [(a.start_time, b.end_time.normalize()) for a, b in out]


def texto_rangos(meses):
    return "; ".join(f"{a:%Y-%m}" if a.strftime("%Y-%m") == b.strftime("%Y-%m") else f"{a:%Y-%m} a {b:%Y-%m}"
                     for a, b in grupos_meses(meses))


def tabla_cobertura(cob):
    t = cob.copy()
    t["pct_mediana"] = (100 * t["filas"] / t["filas"].median()).round(1)
    t = t[["mes", "filas", "pct_mediana", "pasajeros", "incompleto"]]
    t = t.assign(filas=t["filas"].map(fmt), pasajeros=t["pasajeros"].map(fmt),
                 incompleto=t["incompleto"].map({True: "SÍ", False: ""}))
    t.columns = ["Mes", "Filas", "% de la mediana", "Pasajeros", "Incompleto"]
    return t


def inconsistencias(cal, meta, div, resumen, per, cob):
    desc = {c["fieldName"]: c.get("description", "") for c in meta["columns"]}
    L = []
    # clase_vehiculo
    vals = [d["valor"] for d in cal["distribucion_clase_vehiculo"]]
    num = [v for v in vals if str(v).isdigit()]
    L.append(f"- **clase_vehiculo**. Diccionario: «{desc['clase_vehiculo']}». Datos: {len(vals)} valores distintos "
             f"({', '.join(map(str, vals))}); {len(num)} son numéricos. "
             + ("Inconsistente: los valores son texto, no un identificador numérico." if len(num) < len(vals)
                else "Consistente con el diccionario."))
    # tipo_despacho
    vt = [d["valor"] for d in cal["distribucion_tipo_despacho"]]
    L.append(f"- **tipo_despacho**. Diccionario: «{desc['tipo_despacho']}». Datos: {', '.join(map(str, vt))} "
             + ("(texto, no 1/2). Inconsistente." if not set(map(str, vt)) <= {"1", "2"} else "(coincide con 1/2)."))
    # destino
    ld = cal["longitudes_codigo_destino"]
    lo = cal["longitudes_codigo_origen"]
    fmt_l = lambda x: ", ".join(f"{int(d['longitud'])} dígitos: {fmt(d['n'])} filas" for d in x)  # noqa: E731
    mun = set(div["codigo_municipio"])
    dep = set(div["codigo_departamento"])
    r = resumen.copy()
    w = r["pasajeros"]
    es_mun = r["destino"].isin(mun)
    es_dep = r["destino"].isin(dep) & ~es_mun
    o_mun = r["origen"].isin(mun)
    L.append(f"- **municipio_destino_ruta**. Diccionario: «{desc['municipio_destino_ruta']}», pero el campo se llama "
             f"municipio. Longitud de los códigos de destino: {fmt_l(ld)}; de origen: {fmt_l(lo)}. Cruce con DIVIPOLA "
             f"(rutas del periodo, ponderado por pasajeros): {100 * w[es_mun].sum() / w.sum():.2f}% de los pasajeros tiene "
             f"destino que es código de municipio y {100 * w[es_dep].sum() / w.sum():.2f}% solo coincide con código de "
             f"departamento; el origen es municipio en {100 * w[o_mun].sum() / w.sum():.2f}%. "
             f"Rutas de destino sin cruce con DIVIPOLA: {int((~es_mun).sum())} de {len(r)}. "
             f"Rutas seleccionadas con nombre de destino: "
             f"{sum(d in mun for d in {x.split('-')[1] for x in per['rutas']})} de {len({x.split('-')[1] for x in per['rutas']})}.")
    # nivel_servicio
    m = re.findall(r"\d\s+([^\d]+?)(?=\s+\d|$)", desc["nivel_servicio"])
    esperados = {norm(t) for x in m for t in x.split(" - ")} | {norm(x) for x in m}
    obs = [d["valor"] for d in cal["distribucion_nivel_servicio"]]
    fuera = [v for v in obs if norm(v) not in esperados]
    L.append(f"- **nivel_servicio**. Diccionario: «{desc['nivel_servicio']}» (categorías esperadas: "
             f"{', '.join(sorted(esperados))}). Observados: {', '.join(map(str, obs))}. "
             + (f"Valores no previstos en el diccionario: {', '.join(map(str, fuera))}." if fuera
                else "Todos los valores observados están previstos."))
    # cobertura
    inc = cob[cob["incompleto"]]
    med = cob["filas"].median()
    desc_inc = "; ".join(f"{r.mes}: {fmt(r.filas)} filas ({100 * r.filas / med:.1f}% de la mediana)" for r in inc.itertuples())
    L.append(f"- **cobertura temporal**. La descripción del dataset no advierte que haya periodos con reporte incompleto, "
             f"pero la cobertura mensual muestra {len(inc)} meses con menos de {per['umbral_cobertura_mensual']:.0%} de la mediana "
             f"mensual de filas ({fmt(med)}): {texto_rangos(inc['mes'])}. Detalle: {desc_inc}.")
    # fechas
    txt_desc = re.sub(r'<[^>]+>', ' ', meta.get('description', ''))
    m_desde = re.search(r'disponibles desde[^.]*', txt_desc, flags=re.I)
    desde = re.sub(r'\s+', ' ', m_desde.group(0)).strip() if m_desde else '(sin frase de disponibilidad)'
    L.append(f"- **fecha_despacho**. Descripción del dataset: «{desde}». "
             f"Datos: mínima {cal['fecha_min'][:10]}, máxima {cal['fecha_max'][:10]}. Filas con fecha anterior a "
             f"{cal['periodo_config']['inicio']}: {fmt(cal['filas_antes_de_inicio'])}; posterior a {cal['periodo_config']['fin']}: "
             f"{fmt(cal['filas_despues_de_fin'])}; posterior a la fecha de consulta ({cal['fecha_consulta']}): "
             f"{fmt(cal['filas_con_fecha_futura'])}.")
    return "\n".join(L)


def figura_cobertura(cob, cfg, per):
    figs = comun.dir_salida(cfg, "dir_figuras")
    fig, ax = plt.subplots(figsize=(12, 4))
    col = ["C3" if i else "C0" for i in cob["incompleto"]]
    ax.bar(pd.to_datetime(cob["mes"] + "-01"), cob["filas"], width=25, color=col)
    ax.axhline(cob["umbral_filas"].iloc[0], color="k", ls="--", lw=1,
               label=f"umbral = {per['umbral_cobertura_mensual']} x mediana mensual")
    ax.set_ylabel("Filas del dataset por mes (nacional)")
    ax.set_xlabel("Mes")
    ax.set_title("Cobertura mensual del dataset (rojo: mes incompleto)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs / "m1_cobertura_mensual.png", dpi=150)
    plt.close(fig)


def figuras(s, cfg, per, cob):
    figs = comun.dir_salida(cfg, "dir_figuras")
    ven = cfg["anomalias"]["ventana_media_movil_figura"]
    s = s.copy()
    s["par"] = [("<->".join(sorted([o, d]))) for o, d in zip(s["origen"], s["destino"])]
    pares = list(dict.fromkeys(s["par"]))
    fig, axs = plt.subplots(len(pares), 1, figsize=(12, 3.2 * len(pares)), sharex=True, squeeze=False)
    for ax, p in zip(axs[:, 0], pares):
        for i, (rid, g) in enumerate(s[s["par"] == p].groupby("ruta_id", sort=False)):
            c = f"C{i}"
            ax.plot(g["fecha"], g["pasajeros"], color=c, alpha=0.25, lw=0.6)
            ax.plot(g["fecha"], g["pasajeros"].rolling(ven, min_periods=max(1, ven // 2)).mean(), color=c, lw=1.4,
                    label=etiqueta(g.iloc[0]))
        for a, b in grupos_meses(cob.loc[cob["incompleto"], "mes"]):
            ax.axvspan(a, b, color="gray", alpha=0.25, lw=0)
        for n, a, b in comun.particiones_resueltas(cfg, per["fecha_fin"]):
            if n == "pronostico_app":
                continue
            for x in (a, b + pd.Timedelta(days=1)):
                ax.axvline(x, color="k", ls="--", lw=0.8)
            ax.text(a, 1.0, n, transform=ax.get_xaxis_transform(), fontsize=6, va="bottom", ha="left")
        ax.set_ylabel("Pasajeros por día")
        ax.set_title(f"Par de rutas {p} (línea fina: dato diario; línea gruesa: media móvil de {ven} días)", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
    axs[-1, 0].set_xlabel("Fecha")
    fig.suptitle("Pasajeros diarios por ruta (despachos de origen; gris: periodos de reporte incompleto)", y=1.0)
    fig.tight_layout()
    fig.savefig(figs / "m1_series_rutas.png", dpi=150)
    plt.close(fig)

    rutas = list(dict.fromkeys(s["ruta_id"]))
    fig, axs = plt.subplots(len(FLAGS), 1, figsize=(12, 3.2 * len(FLAGS)), sharex=True)
    for ax, (f, tit) in zip(axs, FLAGS):
        m = s[s[f]]
        ax.scatter(m["fecha"], m["ruta_id"].map({r: i for i, r in enumerate(rutas)}), s=10, color="C3")
        ax.set_yticks(range(len(rutas)))
        ax.set_yticklabels(rutas, fontsize=7)
        ax.set_ylim(-0.7, len(rutas) - 0.3)
        ax.set_xlim(s["fecha"].min(), s["fecha"].max())
        ax.set_title(f"{tit}: {len(m)} días marcados", fontsize=10)
        ax.grid(alpha=0.3)
    axs[-1].set_xlabel("Fecha")
    fig.suptitle("Días marcados por cada bandera de anomalía", y=1.0)
    fig.tight_layout()
    fig.savefig(figs / "m1_dias_anomalos.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="ruta al YAML de configuración")
    args = ap.parse_args(argv)
    cfg = comun.cargar_config(args.config)
    proc = comun.dir_salida(cfg, "dir_processed")
    per = comun.leer_periodo(cfg)
    cal = comun.leer_json(proc / "m1_calidad_dataset.json")
    meta = comun.leer_json(proc / f"metadata_{cfg['fuente']['dataset_id']}.json")
    div = pd.read_csv(proc / "divipola_municipios.csv", dtype=str)
    resumen = pd.read_csv(proc / "m1_resumen_rutas.csv", dtype={"origen": str, "destino": str})
    s = pd.read_csv(proc / "m1_series_diarias.csv", dtype={"origen": str, "destino": str},
                    parse_dates=["fecha"])
    sel = pd.read_csv(proc / "m1_rutas_seleccionadas.csv", dtype={"origen": str, "destino": str})
    an = cfg["anomalias"]
    cob = pd.read_csv(proc / "m1_cobertura_mensual.csv")

    nombres = s.drop_duplicates("ruta_id").set_index("ruta_id")
    sel["Ruta"] = [f"{r.ruta_id} ({nombres.loc[r.ruta_id, 'nombre_origen']} → {nombres.loc[r.ruta_id, 'nombre_destino']})"
                   for r in sel.itertuples()]
    t_sel = sel[["par_id", "Ruta", "pasajeros_ruta"]].copy()
    t_sel["pasajeros_ruta"] = t_sel["pasajeros_ruta"].map(fmt)
    t_sel.columns = ["Par", "Ruta (origen → destino)", "Pasajeros en el periodo"]

    txt = f"""# Resumen de datos del Módulo 1 (demanda de pasajeros)

_Generado automáticamente por `describir.py`; no editar a mano._

## Conjunto de datos

- Fuente: datos.gov.co, id `{per['dataset_id']}`, «{meta.get('name')}» ({meta.get('attribution')}). Licencia: {meta.get('license', {}).get('name')}.
- Fecha de descarga: {per['fecha_descarga']}. Última actualización de la fuente: {pd.Timestamp(per['rowsUpdatedAt'], unit='s').date()}.
- Registros del dataset completo: {fmt(cal['total_filas'])}; variables: {len(meta['columns'])}.
- Rango de fechas en el dataset: {cal['fecha_min'][:10]} a {cal['fecha_max'][:10]}.
- Periodo analizado: {per['fecha_inicio']} a {per['fecha_fin']} ({s['fecha'].nunique()} días). Tipos de despacho usados: {', '.join(per['tipos_despacho'])}.
- Registros con pasajeros = 0 y despachos > 0 (dataset completo): {fmt(cal['filas_pasajeros_cero_con_despachos'])}.

## Rutas seleccionadas

{md_tabla(t_sel)}

## Series por ruta

{md_tabla(tabla_rutas(s))}

Banderas (solo marcan, no eliminan): ruta-día en cero = día con despachos > 0 y pasajeros = 0 (toda la ruta-día);
proporción alta = despachos con cero pasajeros / despachos del día > {an['umbral_prop_cero']}; ocupación imposible =
pasajeros/despachos > {an['umbral_ocupacion_imposible']}; atípico = |x − mediana móvil| / (1,4826·MAD_ef) >
{an['umbral_puntaje_robusto']}, con MAD_ef = max(MAD, {an['piso_mad_frac']}·mediana móvil, 1), ventana centrada de
{an['ventana_dias']} días (mínimo {an['min_periodos_ventana']} datos); los días de periodos incompletos no entran a la ventana.
Los días sin registro quedan con pasajeros = NaN.

## Cobertura mensual y periodos incompletos

Un mes es incompleto si sus filas son menos de {per['umbral_cobertura_mensual']} x la mediana mensual de filas
({fmt(cob['filas'].median())}) desde {per['fecha_inicio']}. Meses incompletos: {texto_rangos(cob.loc[cob['incompleto'], 'mes'])}
({int(cob['incompleto'].sum())} de {len(cob)}). La columna `periodo_incompleto` de la serie diaria marca sus días. Periodo analizado
(último mes completo): hasta {per['fecha_fin']}.

{md_tabla(tabla_cobertura(cob))}

Nota sobre 2021-05: hipótesis por verificar — coincide con el Paro Nacional de 2021 (bloqueos viales); podría ser caída
real de demanda y no de reporte. Pendiente verificar con fuente primaria.

## Partición temporal

{md_tabla(tabla_part_def(per, cfg))}

Los días fuera de toda partición (2024, hueco de la fuente) quedan como `sin_uso`. Por ruta y partición (porcentaje y media diaria
calculados solo con días de meses completos; la media usa los días con dato):

{md_tabla(tabla_particion(s))}

## Proporción de despachos con cero pasajeros por ruta (días con despachos)

Se excluyen los días de `periodo_incompleto`.

{md_tabla(tabla_prop_cero(s))}

## Ocupación pasajeros/despachos por ruta (días con despachos > 0)

Se excluyen los días de `periodo_incompleto`. Sirve para calibrar el umbral de ocupación imposible ({an['umbral_ocupacion_imposible']}) frente a la capacidad de los vehículos.

{md_tabla(tabla_ocupacion(s))}

## Inconsistencias diccionario vs. datos

{inconsistencias(cal, meta, div, resumen, per, cob)}

## Figuras

- `modulo1_demanda/figures/m1_series_rutas.png`
- `modulo1_demanda/figures/m1_dias_anomalos.png`
- `modulo1_demanda/figures/m1_cobertura_mensual.png`
"""
    out = comun.dir_salida(cfg, "dir_resultados") / "resumen_datos.md"
    out.write_text(txt, encoding="utf-8")
    figuras(s, cfg, per, cob)
    figura_cobertura(cob, cfg, per)
    print(f"Escrito {out} y figuras.", flush=True)


if __name__ == "__main__":
    main()
