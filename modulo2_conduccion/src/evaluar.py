"""Evaluación final del Módulo 2 con el modelo guardado: métricas por clase, matriz de confusión, política de alertas
(falsas alarmas y distracciones no detectadas por cada 1.000 imágenes según el umbral), ejemplos con Grad-CAM y figuras
comunes (curvas de aprendizaje y diagrama de la arquitectura). No reentrena.

Uso: python modulo2_conduccion/src/evaluar.py [--set evaluacion.modelo=transfer --set alertas.costo_distraccion_no_detectada=10]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ, ruta
from datos_imagenes import argumentos, cargar_configs
from inferencia import cargar_modelo, elegir_modelo, grad_cam, preparar, prob_alerta, superponer
from metricas import evaluar

ETIQ = {"conduccion_segura": "segura", "giro": "giro", "escribir_telefono": "escribir", "hablar_telefono": "hablar", "otros": "otros"}


def leer_probas(carpeta, part, clases):
    d = pd.read_csv(carpeta / f"probabilidades_{part}.csv")
    return d, d[[f"p_{c}" for c in clases]].to_numpy(), d["clase_real"].map({c: i for i, c in enumerate(clases)}).to_numpy()


def tabla_alertas(p_alerta, y_alerta, umbrales):
    filas, n = [], len(y_alerta)
    for u in umbrales:
        pred = p_alerta >= u
        fa, nd = int((pred & ~y_alerta).sum()), int((~pred & y_alerta).sum())
        filas.append({"umbral": u, "falsas_alarmas_por_1000": 1000 * fa / n, "distracciones_no_detectadas_por_1000": 1000 * nd / n,
                      "sensibilidad_alerta": 1 - nd / max(1, y_alerta.sum()), "precision_alerta": (pred & y_alerta).sum() / max(1, pred.sum())})
    return pd.DataFrame(filas)


def figura_ejemplos(modelo, ck, d, proba, clases, indices, titulo, archivo, base_img, inv):
    n = len(indices)
    fig, ejes = plt.subplots(2, n, figsize=(1.75 * n, 4.1))
    for j, i in enumerate(indices):
        fila = d.iloc[i]
        im = Image.open(base_img / inv.loc[fila["id"], "ruta_procesada"])
        arr, x = preparar(im, ck)
        _, cam, c = grad_cam(modelo, ck["modelo"], x)
        ejes[0, j].imshow(arr)
        ejes[0, j].set_title(f"real: {ETIQ[fila['clase_real']]}\npred: {ETIQ[clases[c]]} ({proba[i].max():.2f})", fontsize=7)
        ejes[1, j].imshow(superponer(arr, cam))
        for e in (ejes[0, j], ejes[1, j]):
            e.axis("off")
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(archivo, dpi=130)
    plt.close(fig)


def figura_curvas(cfg, figs):
    fig, ejes = plt.subplots(1, 2, figsize=(11, 3.8))
    hay = False
    for ax, m in zip(ejes, ("cnn_cero", "transfer")):
        f = RAIZ / cfg["rutas"]["resultados"] / m / "historia.json"
        if not f.exists():
            ax.axis("off")
            continue
        h = pd.DataFrame(json.loads(f.read_text(encoding="utf-8")))
        mejor = int(h.loc[h["val_f1_macro"].idxmax(), "epoca"])
        ax.plot(h["epoca"], h["train_loss"], label="pérdida de entrenamiento")
        ax.plot(h["epoca"], h["val_loss"], label="pérdida de validación")
        ax.axvline(mejor, color="#d62728", ls="--", label=f"modelo elegido (época {mejor}, mayor F1 de validación)")
        ax.set_xlabel("época"); ax.set_ylabel("entropía cruzada"); ax.set_title(m, fontsize=10)
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
        hay = True
    if hay:
        fig.tight_layout()
        fig.savefig(figs / "m2_curvas_aprendizaje.png", dpi=130)
    plt.close(fig)


def figura_arquitectura(modelo, ck, figs):
    """Diagrama de bloques de la red evaluada: capa, forma de salida y parámetros entrenables."""
    import torch
    lado = ck["lado"]
    filas, x = [("entrada", f"3×{lado}×{lado}", 0)], torch.zeros(1, 3, lado, lado)
    with torch.no_grad():
        if ck["modelo"] == "cnn_cero":
            capas = list(modelo.features)
            for k in range(0, len(capas), 4):
                bloque = capas[k:k + 4]
                for c in bloque:
                    x = c(x)
                n = sum(p.numel() for c in bloque for p in c.parameters())
                filas.append((f"Conv 3×3 ({bloque[0].out_channels}) + BN + ReLU + MaxPool", "×".join(map(str, x.shape[1:])), n))
            n = sum(p.numel() for p in modelo.cabeza.parameters())
            filas.append((f"GAP + Dropout({ck['config']['cnn_cero']['dropout']}) + Lineal → softmax", str(len(ck["clases"])), n))
        else:
            for k, b in enumerate(modelo.bloques):
                x = b(x)
                n = sum(p.numel() for p in b.parameters() if p.requires_grad)
                filas.append((f"bloque {k} de {ck['config']['transfer']['base']}" + ("" if n else " (congelado)"), "×".join(map(str, x.shape[1:])), n))
            n = sum(p.numel() for p in modelo.cabeza.parameters())
            filas.append(("GAP + Dropout + Lineal → softmax", str(len(ck["clases"])), n))
    total = sum(f[2] for f in filas)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(filas) + 0.9))
    ax.axis("off")
    for i, (nombre, forma, n) in enumerate(filas):
        y = 1 - (i + 0.5) / len(filas)
        ax.text(0.02, y, nombre, fontsize=8.5, va="center", bbox=dict(boxstyle="round,pad=0.35", fc="#eef5fc", ec="#1f77b4"))
        ax.text(0.66, y, forma, fontsize=8.5, va="center", family="monospace")
        ax.text(0.98, y, f"{n:,}".replace(",", "."), fontsize=8.5, va="center", ha="right", family="monospace")
    ax.set_title(f"Arquitectura de {ck['modelo']} — salida (C×H×W) y parámetros entrenables por bloque (total {total:,})".replace(",", "."), fontsize=9.5)
    fig.tight_layout()
    fig.savefig(figs / f"m2_arquitectura_{ck['modelo']}.png", dpi=130)
    plt.close(fig)


def main():
    args = argumentos(__doc__).parse_args()
    cfg, cfg_datos = cargar_configs(args)
    nombre = elegir_modelo(cfg)
    modelo, ck = cargar_modelo(cfg, nombre)
    clases = ck["clases"]
    carpeta, figs, res = RAIZ / cfg["rutas"]["resultados"] / nombre, ruta(cfg_datos, "figuras"), RAIZ / cfg["rutas"]["resultados"]
    d_val, p_val, y_val = leer_probas(carpeta, "validacion", clases)
    d_te, p_te, y_te = leer_probas(carpeta, "prueba", clases)
    m = evaluar(y_te, p_te, clases)

    # ---- matriz de confusión
    mc = np.array(m["matriz_confusion"])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(mc, cmap="Blues")
    for i in range(len(clases)):
        for j in range(len(clases)):
            ax.text(j, i, str(mc[i, j]), ha="center", va="center", fontsize=9, color="white" if mc[i, j] > mc.max() / 2 else "black")
    ax.set_xticks(range(len(clases)), [ETIQ[c] for c in clases], rotation=30)
    ax.set_yticks(range(len(clases)), [ETIQ[c] for c in clases])
    ax.set_xlabel("clase predicha"); ax.set_ylabel("clase real")
    ax.set_title(f"Matriz de confusión en prueba — {nombre} (exactitud {m['exactitud']:.3f}, F1 macro {m['f1_macro']:.3f})", fontsize=9)
    fig.tight_layout(); fig.savefig(figs / "m2_matriz_confusion.png", dpi=130); plt.close(fig)

    # ---- política de alertas: el umbral se elige en validación; se reporta en prueba
    al = cfg["alertas"]
    con = al["clases_con_alerta"]
    ya_val, ya_te = np.isin(d_val["clase_real"], con), np.isin(d_te["clase_real"], con)
    pa_val, pa_te = prob_alerta(p_val, clases, con), prob_alerta(p_te, clases, con)
    t_val, t_te = tabla_alertas(pa_val, ya_val, al["umbrales"]), tabla_alertas(pa_te, ya_te, al["umbrales"])
    c_nd, c_fa = float(al["costo_distraccion_no_detectada"]), float(al["costo_falsa_alarma"])
    for t in (t_val, t_te):
        t["costo_por_1000"] = c_nd * t["distracciones_no_detectadas_por_1000"] + c_fa * t["falsas_alarmas_por_1000"]
    u = float(t_val.loc[t_val["costo_por_1000"].idxmin(), "umbral"]) if al["umbral"] == "auto" else float(al["umbral"])
    t_te.round(3).to_csv(res / "alertas_umbrales.csv", index=False)
    (res / "umbral_alerta.json").write_text(json.dumps({
        "umbral": u, "elegido_en": "validacion", "modelo": nombre, "clases_con_alerta": con,
        "costo_distraccion_no_detectada": c_nd, "costo_falsa_alarma": c_fa,
        "prevalencia_alerta_prueba": float(ya_te.mean())}, indent=2, ensure_ascii=False), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(t_te["umbral"], t_te["falsas_alarmas_por_1000"], marker="o", label="falsas alarmas")
    ax.plot(t_te["umbral"], t_te["distracciones_no_detectadas_por_1000"], marker="s", label="distracciones no detectadas")
    ax.axvline(u, color="#d62728", ls="--", label=f"umbral elegido en validación ({u})")
    ax.set_xlabel("umbral sobre P(alerta) = P(escribir) + P(hablar) + P(otros)"); ax.set_ylabel("casos por cada 1.000 imágenes de prueba")
    ax.set_title(f"Errores de la alerta según el umbral — {nombre}", fontsize=10); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "m2_alertas_umbral.png", dpi=130); plt.close(fig)

    # ---- ejemplos con Grad-CAM: aciertos (repartidos por clase) y errores (los de mayor confianza)
    inv = pd.read_csv(ruta(cfg_datos, "inventario")).set_index("id")
    base_img = ruta(cfg_datos, "procesado")
    n_ej = int(cfg["evaluacion"]["n_ejemplos"])
    rng = np.random.default_rng(int(cfg["evaluacion"]["semilla_ejemplos"]))
    pred = p_te.argmax(1)
    bien, mal = np.flatnonzero(pred == y_te), np.flatnonzero(pred != y_te)
    ix_bien = []
    for k in range(len(clases)):
        cand = bien[y_te[bien] == k]
        ix_bien += list(rng.choice(cand, size=min(len(cand), n_ej // len(clases)), replace=False))
    ix_mal = []
    for k in range(len(clases)):                 # por clase real, los errores más confiados
        cand = mal[y_te[mal] == k]
        ix_mal += list(cand[np.argsort(-p_te[cand].max(1))][: n_ej // len(clases)])
    figura_ejemplos(modelo, ck, d_te, p_te, clases, ix_bien, f"Imágenes de prueba bien clasificadas y su Grad-CAM — {nombre}", figs / "m2_gradcam_aciertos.png", base_img, inv)
    figura_ejemplos(modelo, ck, d_te, p_te, clases, ix_mal, f"Imágenes de prueba mal clasificadas (errores más confiados por clase) y su Grad-CAM — {nombre}", figs / "m2_gradcam_errores.png", base_img, inv)
    figura_curvas(cfg, figs)
    figura_arquitectura(modelo, ck, figs)

    # ---- reporte
    fila_u = t_te[t_te["umbral"] == u].iloc[0] if (t_te["umbral"] == u).any() else tabla_alertas(pa_te, ya_te, [u]).iloc[0]
    md = [f"# Módulo 2 — Evaluación final en prueba ({nombre})", "",
          f"Exactitud **{m['exactitud']:.3f}**, F1 macro **{m['f1_macro']:.3f}** sobre {m['n']} imágenes.", "",
          "| clase | precisión | sensibilidad | F1 | n |", "|---|---|---|---|---|"]
    md += [f"| {c} | {v['precision']:.3f} | {v['sensibilidad']:.3f} | {v['f1']:.3f} | {v['n']} |" for c, v in m["por_clase"].items()]
    md += ["", "## Política de alertas", "",
           f"Con alerta: {', '.join(con)}. P(alerta) es la suma de sus probabilidades. Prevalencia de imágenes con alerta en prueba: {100 * ya_te.mean():.1f} %. "
           f"Umbral elegido en validación con costo {c_nd:g}:{c_fa:g} (no detectada : falsa alarma): **{u}**.", "",
           "| umbral | falsas alarmas por 1.000 | distracciones no detectadas por 1.000 | sensibilidad | precisión | costo por 1.000 |", "|---|---|---|---|---|---|"]
    md += [f"| {r.umbral} | {r.falsas_alarmas_por_1000:.0f} | {r.distracciones_no_detectadas_por_1000:.0f} | {r.sensibilidad_alerta:.3f} | {r.precision_alerta:.3f} | {r.costo_por_1000:.0f} |" for r in t_te.itertuples()]
    md += ["", "Ejemplos mostrados (id, real, predicha, confianza):", ""]
    for nom, ix in (("bien clasificadas", ix_bien), ("mal clasificadas", ix_mal)):
        md += [f"- {nom}: " + "; ".join(f"{d_te.iloc[i]['id']} ({ETIQ[d_te.iloc[i]['clase_real']]}→{ETIQ[clases[pred[i]]]}, {p_te[i].max():.2f})" for i in ix)]
    (res / "evaluacion_final.md").write_text("\n".join(md), encoding="utf-8")
    (res / "evaluacion_final.json").write_text(json.dumps({"modelo": nombre, "prueba": m, "umbral_alerta": u,
        "en_umbral": {k: float(fila_u[k]) for k in ("falsas_alarmas_por_1000", "distracciones_no_detectadas_por_1000", "sensibilidad_alerta", "precision_alerta")}}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
