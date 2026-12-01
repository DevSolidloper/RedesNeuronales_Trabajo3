"""Figuras de la fase B2 (150 dpi, en español) a partir de los resultados guardados en resultados/ y models/.

Una función por figura; `generar_todas(cfg)` las produce las que tengan sus entradas disponibles.
Uso: python modulo1_demanda/src/figuras.py [--set figuras.dpi=100]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import comun  # noqa: E402
import modelos as mod  # noqa: E402
from common import configuracion  # noqa: E402

BASES = ["ingenuo_estacional", "lineal", "ets"]
REDES = ["mlp", "rnn"]
COLOR = {"ingenuo_estacional": "#8c8c8c", "lineal": "#dd8452", "ets": "#55a868", "mlp": "#4c72b0", "rnn": "#c44e52"}
NOMBRE = {"ingenuo_estacional": "Ingenuo estacional", "lineal": "Ridge (lineal)", "ets": "ETS (Holt-Winters)",
          "mlp": "MLP", "rnn": "RNN"}


def _dir(cfg, clave):
    d = comun.RAIZ / cfg["salidas"][clave]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _json(cfg, nombre):
    ruta = _dir(cfg, "dir_resultados") / nombre
    return comun.leer_json(ruta) if ruta.exists() else None


def _guardar(cfg, fig, nombre):
    ruta = _dir(cfg, "dir_figuras") / nombre
    fig.savefig(ruta, dpi=int(cfg["figuras"]["dpi"]), bbox_inches="tight")
    plt.close(fig)
    return ruta


# ----------------------------------------------------------------------------------------------------------------------
def fig_busqueda(cfg, modelo):
    ruta = _dir(cfg, "dir_resultados") / f"busqueda_{modelo}.csv"
    if not ruta.exists():
        return None
    df = pd.read_csv(ruta).dropna(subset=["mase_validacion"]).sort_values("mase_validacion").reset_index(drop=True)
    claves = cfg["busqueda"].get("hiperparametros_figura", {}).get(modelo, [])
    n = 1 + len(claves) if modelo in REDES else 2
    fig, axs = plt.subplots(1, n, figsize=(4.6 * n, 4.2))
    axs = np.atleast_1d(axs)
    ax = axs[0]
    ax.bar(np.arange(len(df)), df["mase_validacion"], color=COLOR[modelo])
    ax.set_ylim(df["mase_validacion"].min() * 0.95, df["mase_validacion"].max() * 1.02)
    ax.set_xlabel("configuración (ordenadas de mejor a peor)")
    ax.set_ylabel("MASE medio en validación")
    ax.set_title(f"{NOMBRE[modelo]}: {len(df)} configuraciones")
    if modelo in REDES:
        for ax, k in zip(axs[1:], claves):
            x = df[k]
            if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
                cats = sorted(x.astype(str).unique())
                pos = x.astype(str).map({c: i for i, c in enumerate(cats)})
                ax.scatter(pos + np.random.default_rng(0).uniform(-0.12, 0.12, len(df)), df["mase_validacion"], color=COLOR[modelo])
                ax.set_xticks(range(len(cats)), cats)
            else:
                ax.scatter(x, df["mase_validacion"], color=COLOR[modelo])
                if (x > 0).all() and x.max() / x.min() > 20:
                    ax.set_xscale("log")
            ax.set_xlabel(k)
            ax.set_ylabel("MASE de validación")
            ax.set_title(f"MASE vs {k.split('.')[-1]}")
    elif modelo == "lineal":
        d = pd.read_csv(ruta)
        d["alpha"] = d["lineal.alphas"].map(lambda s: json.loads(s)[0])
        axs[1].plot(d["alpha"], d["mase_validacion"], "o-", color=COLOR[modelo])
        axs[1].set_xscale("log")
        axs[1].set_xlabel("alpha (Ridge)")
        axs[1].set_ylabel("MASE de validación")
        axs[1].set_title("MASE vs alpha")
    else:
        d = pd.read_csv(ruta)
        d["serie"] = d.apply(lambda r: f"tend={'amort.' if r['ets.amortiguada'] else (r['ets.tendencia'] if isinstance(r['ets.tendencia'], str) else 'ninguna')}, est={r['ets.estacionalidad']}", axis=1)
        for nom, g in d.groupby("serie"):
            g = g.sort_values("ets.n_dias_historia")
            axs[1].plot(g["ets.n_dias_historia"], g["mase_validacion"], "o-", label=nom)
        axs[1].set_xlabel("días de historia")
        axs[1].set_ylabel("MASE de validación")
        axs[1].legend(fontsize=7)
        axs[1].set_title("MASE vs ventana")
    fig.tight_layout()
    return _guardar(cfg, fig, f"m1_busqueda_{modelo}.png")


# ----------------------------------------------------------------------------------------------------------------------
def fig_curvas(cfg, modelo):
    h = _json(cfg, f"historia_{modelo}_final.json")
    if h is None:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ep = np.arange(1, len(h["perdida_validacion"]) + 1)
    ax.plot(ep, h["perdida_entrenamiento"], label="entrenamiento")
    ax.plot(ep, h["perdida_validacion"], label="validación")
    ax.axvline(h["epoca_elegida"], color="k", ls="--", lw=1, label=f"época elegida ({h['epoca_elegida']})")
    ax.set_xlabel("época")
    ax.set_ylabel("pérdida total (en unidades de s_r)")
    ax.set_title(f"Curvas de aprendizaje del {NOMBRE[modelo]} final (parada temprana)")
    ax.legend()
    return _guardar(cfg, fig, f"m1_curvas_aprendizaje_{modelo}.png")


# ----------------------------------------------------------------------------------------------------------------------
def _params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def _capas_densas(seq, entrada):
    """Describe un nn.Sequential de _capas_densas (Linear [+ norma] + ReLU + Dropout) como lista de cajas."""
    import torch.nn as nn
    cajas, d, i, mods = [], entrada, 0, list(seq)
    while i < len(mods):
        m = mods[i]
        if isinstance(m, nn.Linear):
            extra, par, j = [], _params(m), i + 1
            while j < len(mods) and not isinstance(mods[j], nn.Linear):
                x = mods[j]
                if isinstance(x, (nn.LayerNorm, nn.BatchNorm1d)):
                    extra.append(type(x).__name__)
                    par += _params(x)
                elif isinstance(x, nn.ReLU):
                    extra.append("ReLU")
                elif isinstance(x, nn.Dropout):
                    extra.append(f"Dropout({x.p})")
                j += 1
            cajas.append((f"Densa {m.in_features} → {m.out_features}", " + ".join(extra), par))
            d, i = m.out_features, j
        else:
            i += 1
    return cajas, d


def arquitectura(modelo, meta):
    """Lista de bloques (título, [cajas (línea1, línea2, parámetros)]) generada desde el modelo instanciado."""
    cfg = meta["config"]
    C = len(cfg["datos"]["columnas_calendario"])
    L, H = int(cfg["muestras"]["ventana_dias"]), int(cfg["muestras"]["horizonte"])
    R = len(meta["rutas"])
    if modelo == "mlp":
        dx = 2 * L + L * C + H * C
        red = mod.MLP(dx + 2 * H, R, H, cfg["mlp"])
        e = int(cfg["mlp"]["dim_embedding_ruta"])
        cajas = [(f"Entradas aplanadas: {dx + 2 * H}", f"ventana {L}×2 + calendario pasado {L}×{C} + calendario futuro {H}×{C} + rezago anual {H}×2", 0),
                 (f"Embedding de ruta {R} → {e}", "", _params(red.emb)),
                 (f"Concatenar → {dx + 2 * H + e}", "", 0)]
        c, d = _capas_densas(red.cuerpo, dx + 2 * H + e)
        cajas += c
        cajas.append((f"Densa {d} → {2 * H}", "a (media) y b (exceso del cuantil)", _params(red.salida)))
        cajas.append(("Salidas", "μ = s·softplus(a);  q90 = μ + s·softplus(b)", 0))
        return red, [("MLP", cajas)]
    red = mod.RNN(2 + C, C + 2, R, H, cfg["rnn"])
    u, e = int(cfg["rnn"]["unidades"]), int(cfg["rnn"]["dim_embedding_ruta"])
    enc = [(f"Entrada: {L} pasos × {2 + C}", "y/s, bandera de imputado, calendario del día", 0),
           (f"{cfg['rnn']['celda'].upper()} {2 + C} → {u}", f"{cfg['rnn']['n_capas']} capa(s), dropout entre capas {cfg['rnn']['dropout']}", _params(red.enc)),
           (f"Estado final (día t): {u}", "", 0)]
    din = u + 1 + C + 2 + e
    dec = [(f"Para cada h = 1..{H}: concatenar {din}", f"estado {u} + h/H 1 + calendario t+h {C} + rezago 2 + embedding {e}", 0),
           (f"Embedding de ruta {R} → {e}", "", _params(red.emb))]
    c, d = _capas_densas(red.dec, din)
    dec += c
    dec.append((f"Densa {d} → 2", "a (media) y b (exceso del cuantil) por h", _params(red.salida)))
    dec.append(("Salidas (H × 2)", "μ = s·softplus(a);  q90 = μ + s·softplus(b)", 0))
    return red, [("Codificador recurrente", enc), ("Decodificador directo (MLP compartido)", dec)]


def fig_arquitectura(cfg, modelo):
    ruta = comun.RAIZ / cfg["salidas"]["dir_modelos"] / f"{modelo}_final.json"
    if not ruta.exists():
        return None
    meta = comun.leer_json(ruta)
    red, bloques = arquitectura(modelo, meta)
    total = _params(red)
    nmax = max(len(b[1]) for b in bloques)
    fig, ax = plt.subplots(figsize=(6.2 * len(bloques), 1.15 * nmax + 1.5))
    ax.set_xlim(0, 6.2 * len(bloques))
    ax.set_ylim(0, 1.15 * nmax + 1.2)
    ax.axis("off")
    for k, (titulo, cajas) in enumerate(bloques):
        x0, y = 0.3 + 6.2 * k, 1.15 * nmax + 0.5
        ax.text(x0 + 2.8, y + 0.3, titulo, ha="center", fontsize=11, weight="bold")
        for i, (l1, l2, par) in enumerate(cajas):
            yy = y - 1.15 * (i + 1) + 0.2
            ax.add_patch(FancyBboxPatch((x0, yy), 5.6, 0.85, boxstyle="round,pad=0.02", fc="#dbe5f1", ec="k"))
            ax.text(x0 + 2.8, yy + 0.58, l1, ha="center", fontsize=9, weight="bold")
            ax.text(x0 + 2.8, yy + 0.3, l2, ha="center", fontsize=7)
            ax.text(x0 + 2.8, yy + 0.08, f"parámetros entrenables: {par:,}" if par else "sin parámetros", ha="center", fontsize=7, color="#444")
            if i < len(cajas) - 1:
                ax.annotate("", xy=(x0 + 2.8, yy - 0.28), xytext=(x0 + 2.8, yy), arrowprops=dict(arrowstyle="->"))
    if len(bloques) > 1:
        ax.annotate("", xy=(6.2, 1.15 * nmax * 0.55), xytext=(5.9, 1.15 * nmax * 0.55), arrowprops=dict(arrowstyle="->"))
    ax.set_title(f"Arquitectura del {NOMBRE[modelo]} final: {total:,} parámetros entrenables en total "
                 f"(la suma por cajas es {total:,})", fontsize=11)
    return _guardar(cfg, fig, f"m1_arquitectura_{modelo}.png")


# ----------------------------------------------------------------------------------------------------------------------
def fig_semillas(cfg):
    dfs = {m: pd.read_csv(_dir(cfg, "dir_resultados") / f"semillas_{m}.csv") for m in REDES
           if (_dir(cfg, "dir_resultados") / f"semillas_{m}.csv").exists()}
    if not dfs:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (part, tit) in zip(axs, [("prueba", "Prueba (jul-dic 2023)"), ("prueba_fuera_de_tiempo", "Prueba fuera de tiempo (2025-2026)")]):
        datos = [d[f"{part}_MASE"].to_numpy() for d in dfs.values()]
        bp = ax.boxplot(datos, tick_labels=[f"{NOMBRE[m]}\n(n={len(d)})" for m, d in dfs.items()], patch_artist=True, widths=0.5)
        for patch, m in zip(bp["boxes"], dfs):
            patch.set_facecolor(COLOR[m])
            patch.set_alpha(0.6)
        for i, d in enumerate(datos):
            ax.scatter(np.random.default_rng(1).uniform(i + 0.8, i + 1.2, len(d)), d, s=10, color="k", alpha=0.5, zorder=3)
        for m in BASES:
            r = _json(cfg, f"metricas_{m}_final.json")
            if r:
                v = r[part]["agregado"]["MASE"]
                ax.axhline(v, color=COLOR[m], ls="--", lw=1.5, label=f"{NOMBRE[m]} (determinista): {v:.3f}")
        ax.set_ylabel("MASE medio entre rutas")
        ax.set_title(tit)
        ax.legend(fontsize=7)
    fig.suptitle("Variabilidad por semilla de las redes (mejor config) frente a las líneas base")
    fig.tight_layout()
    return _guardar(cfg, fig, "m1_semillas_boxplot.png")


# ----------------------------------------------------------------------------------------------------------------------
def _mejor_por_validacion(cfg, familias):
    pares = []
    for m in familias:
        r = _json(cfg, f"metricas_{m}_final.json")
        if r:
            pares.append((r["validacion"]["agregado"]["MASE"], m))
    return min(pares)[1] if pares else None


def fig_pronostico(cfg):
    red, base = _mejor_por_validacion(cfg, REDES), _mejor_por_validacion(cfg, BASES)
    if red is None or base is None:
        return None
    res = _dir(cfg, "dir_resultados")
    pr = {m: pd.read_csv(res / f"predicciones_{m}_final.csv", parse_dates=["origen", "fecha"]) for m in (red, base)}
    pr = {m: d[d["particion"] == "prueba"] for m, d in pr.items()}
    cfg_d = comun.cargar_config(comun.RAIZ / cfg["datos"]["config_datos"])
    cal = pd.read_csv(comun.dir_salida(cfg_d, "dir_processed") / cfg["datos"]["archivo_calendario"], parse_dates=["fecha"])
    o0 = pr[red]["origen"].min()
    paso = int(cfg["figuras"]["origen_cada_dias"])
    H = int(cfg["muestras"]["horizonte"])
    origenes = [o0 + pd.Timedelta(days=paso * k) for k in range(0, 10)]
    origenes = [o for o in origenes if o in set(pr[red]["origen"]) and o + pd.Timedelta(days=H) <= pr[red]["fecha"].max()]
    rutas = sorted(pr[red]["ruta"].unique())
    fig, axs = plt.subplots(2, 5, figsize=(24, 8), sharex=True)
    fin = cal[(cal["fecha"] >= pr[red]["fecha"].min()) & (cal["fecha"] <= pr[red]["fecha"].max()) & cal["temporada_fin_de_anio"]]
    for ax, r in zip(axs.ravel(), rutas):
        real = pr[red][(pr[red]["ruta"] == r) & (pr[red]["valido"] == 1)].drop_duplicates("fecha").sort_values("fecha")
        ax.plot(real["fecha"], real["y"], color="k", lw=1, label="real")
        if len(fin):
            ax.axvspan(fin["fecha"].min(), fin["fecha"].max(), color="gold", alpha=0.25, label="temporada de fin de año")
        for m, ls in ((red, "-"), (base, "--")):
            d = pr[m][(pr[m]["ruta"] == r) & pr[m]["origen"].isin(origenes)]
            for k, (o, g) in enumerate(d.groupby("origen")):
                g = g.sort_values("fecha")
                ax.plot(g["fecha"], g["yhat"], ls, color=COLOR[m], lw=1.3, label=f"{NOMBRE[m]} (ŷ)" if k == 0 else None)
                ax.fill_between(g["fecha"], g["yhat"], g["q90"], color=COLOR[m], alpha=0.18, label=f"{NOMBRE[m]}: hasta q90" if k == 0 else None)
        ax.set_title(r, fontsize=10)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"Prueba (jul-dic 2023): pronósticos a {H} días desde orígenes cada {paso} días (sin solape). "
                 f"Mejor red por validación: {NOMBRE[red]}; mejor línea base por validación: {NOMBRE[base]}", fontsize=12)
    fig.tight_layout()
    return _guardar(cfg, fig, "m1_pronostico_vs_real.png")


# ----------------------------------------------------------------------------------------------------------------------
def fig_error_horizonte(cfg):
    res = _dir(cfg, "dir_resultados")
    H = int(cfg["muestras"]["horizonte"])
    hs = np.arange(1, H + 1)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for j, (part, tit) in enumerate([("prueba", "Prueba"), ("prueba_fuera_de_tiempo", "Prueba fuera de tiempo")]):
        for i, met in enumerate(["MAE", "MASE"]):
            ax = axs[i, j]
            for m in BASES:
                r = _json(cfg, f"metricas_{m}_final.json")
                if r:
                    ax.plot(hs, [r[part]["por_h"][str(h)][met] for h in hs], color=COLOR[m], label=NOMBRE[m])
            for m in REDES:
                d = _json(cfg, f"semillas_{m}_detalle.json")
                if d:
                    a = np.array([[v[part]["por_h"][str(h)][met] for h in hs] for v in d["metricas_por_semilla"].values()])
                    ax.plot(hs, a.mean(0), color=COLOR[m], lw=2, label=f"{NOMBRE[m]} (media de {len(a)} semillas)")
                    ax.fill_between(hs, a.min(0), a.max(0), color=COLOR[m], alpha=0.2)
            ax.set_title(f"{tit}: {met} por horizonte")
            ax.set_ylabel(met)
            if i == 1:
                ax.set_xlabel("horizonte h (días)")
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return _guardar(cfg, fig, "m1_error_horizonte.png")


def generar_todas(cfg):
    out = []
    for m in ("mlp", "rnn", "lineal", "ets"):
        out.append(fig_busqueda(cfg, m))
    for m in REDES:
        out += [fig_curvas(cfg, m), fig_arquitectura(cfg, m)]
    out += [fig_semillas(cfg), fig_pronostico(cfg), fig_error_horizonte(cfg)]
    return [str(o) for o in out if o]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    configuracion.agregar_argumentos(ap, "modulo1_demanda/configs/modelos.yaml")
    a = ap.parse_args(argv)
    ruta = Path(a.config)
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    for f in generar_todas(cfg):
        print("figura:", f)


if __name__ == "__main__":
    main()
