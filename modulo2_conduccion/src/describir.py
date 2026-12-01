"""Análisis descriptivo del dataset: resumen_datos.md y figuras (distribución, iluminación, ejemplos)."""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_config, parser, ruta
from particion import grupos_para

NOMBRES = {"conduccion_segura": "Conducción segura", "giro": "Giro", "escribir_telefono": "Escribir en el teléfono",
           "hablar_telefono": "Hablar por teléfono", "otros": "Otros"}
# Mapeo de las clases del artículo (inglés) a las claves estables
CLASES_ARTICULO = {"Safe Driving": "conduccion_segura", "Turning": "giro", "Talking on the Phone": "hablar_telefono",
                   "Texting on the Phone": "escribir_telefono", "Others": "otros"}
# Frases clave para extraer citas textuales del artículo
CLAVES_CITAS = ["collected in", "two separate personal", "drivers aged", "Data collection spanned", "high-resolution images",
                "Each image has a resolution", "Data augmentation was used", "Extended images were stored",
                "Online data augmentation", "Augmentation was performed online", "Each image was manually annotated"]


def texto_articulo(cfg):
    p = ruta(cfg, "fuentes") / cfg["articulo"]["archivo_xml"]
    if not p.exists():
        return None
    t = p.read_text(encoding="utf-8")
    cuerpo = t[t.find("<body"):t.find("</body>")]
    cuerpo = re.sub(r"<[^>]+>", " ", cuerpo)
    return re.sub(r"\s+", " ", cuerpo)


def citas(texto):
    out, vistos = [], set()
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", texto):
        if any(k in s for k in CLAVES_CITAS) and s not in vistos:
            vistos.add(s)
            out.append(s.replace("�", "-").strip())
    return out


def tabla_md(df, indice=True):
    """Tabla en Markdown (sin depender de tabulate)."""
    d = df.reset_index() if indice else df
    cols = [str(c) for c in d.columns]
    if indice and not d.columns[0] or (indice and str(d.columns[0]).startswith("index")):
        cols[0] = ""
    filas = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in d.itertuples(index=False):
        filas.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(filas)


def vecinos_clase(E, grupos, clases_ix, k_clases, bloque=512):
    """Para cada imagen, clase de su vecino más cercano de OTRO grupo. Devuelve matriz clase real x clase del vecino."""
    n = len(E)
    nn = np.zeros(n, dtype=int)
    for i0 in range(0, n, bloque):
        S = E[i0:i0 + bloque] @ E.T
        S[grupos[i0:i0 + bloque, None] == grupos[None, :]] = -2.0   # excluye su propio grupo (incluye ella misma)
        nn[i0:i0 + bloque] = S.argmax(1)
    M = np.zeros((k_clases, k_clases))
    for a, b in zip(clases_ix, clases_ix[nn]):
        M[a, b] += 1
    return M / M.sum(1, keepdims=True)


def main():
    args = parser(__doc__).parse_args()
    cfg = cargar_config(args.config)
    dpi = cfg["descripcion"]["dpi"]
    clases = cfg["clases"]["orden"]
    inv = pd.read_csv(ruta(cfg, "inventario"))
    pt = pd.read_csv(ruta(cfg, "particion"))
    pares = pd.read_csv(ruta(cfg, "pares_similares"))
    fuga = json.loads((ruta(cfg, "resultados") / "verificacion_fuga.json").read_text(encoding="utf-8"))
    fig_dir = ruta(cfg, "figuras")
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir = ruta(cfg, "resultados")
    res_dir.mkdir(parents=True, exist_ok=True)
    base = ruta(cfg, "procesado")
    inv["clase_nombre"] = inv["clase"].map(NOMBRES)
    inv["particion"] = pt["particion"].to_numpy()
    colores = dict(zip(clases, plt.cm.tab10.colors))

    # ---- Distribución por clase
    cnt = inv["clase"].value_counts().reindex(clases)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([NOMBRES[c] for c in clases], cnt.values, color=[colores[c] for c in clases])
    for i, v in enumerate(cnt.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set(ylabel="Número de imágenes", title="Distribución de imágenes por clase")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / "m2_distribucion_clases.png", dpi=dpi)
    plt.close(fig)

    # ---- Distribución por partición
    tab_p = pd.crosstab(inv["clase"], inv["particion"]).reindex(index=clases, columns=list(cfg["particion"]["proporciones"]))
    fig, ax = plt.subplots(figsize=(8, 4))
    izq = np.zeros(len(clases))
    for p, col in zip(tab_p.columns, ["tab:blue", "tab:orange", "tab:green"]):
        ax.barh([NOMBRES[c] for c in clases], tab_p[p].values, left=izq, label=p, color=col)
        izq += tab_p[p].values
    ax.set(xlabel="Número de imágenes", title="Imágenes por clase y partición (partición por grupos)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "m2_distribucion_particiones.png", dpi=dpi)
    plt.close(fig)

    # ---- Iluminación, contraste, nitidez
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    inv["log_nitidez"] = np.log10(inv["nitidez"].clip(lower=1e-3))
    for a, col, tit in zip(ax, ["brillo", "contraste", "log_nitidez"],
                           ["Brillo medio (canal L)", "Contraste (desv. estándar de L)", "Nitidez: log10 de la varianza del laplaciano"]):
        a.boxplot([inv.loc[inv["clase"] == c, col] for c in clases], tick_labels=[NOMBRES[c] for c in clases], showfliers=False)
        a.set_title(tit, fontsize=10)
        plt.setp(a.get_xticklabels(), rotation=25, ha="right", fontsize=8)
    fig.suptitle("Variabilidad de iluminación, contraste y nitidez por clase")
    fig.tight_layout()
    fig.savefig(fig_dir / "m2_iluminacion.png", dpi=dpi)
    plt.close(fig)

    # ---- Ejemplos
    k = cfg["descripcion"]["ejemplos_por_clase"]
    rng = np.random.default_rng(cfg["descripcion"]["semilla_ejemplos"])
    fig, ax = plt.subplots(len(clases), k, figsize=(2.6 * k, 2.6 * len(clases)))
    for i, c in enumerate(clases):
        sub = inv[inv["clase"] == c]
        for j, ix in enumerate(rng.choice(sub.index, k, replace=False)):
            a = ax[i, j]
            a.imshow(Image.open(base / inv.loc[ix, "ruta_procesada"]))
            a.set_xticks([]); a.set_yticks([])
            if j == 0:
                a.set_ylabel(NOMBRES[c], fontsize=9)
            a.set_title(inv.loc[ix, "id"], fontsize=7)
    fig.suptitle("Ejemplos por clase (selección aleatoria con semilla fija)")
    fig.tight_layout()
    fig.savefig(fig_dir / "m2_ejemplos_clases.png", dpi=dpi)
    plt.close(fig)

    # ---- Medidas para el texto
    res = inv.groupby("clase").agg(n=("id", "size"), brillo_med=("brillo", "median"), brillo_iqr=("brillo", lambda s: s.quantile(.75) - s.quantile(.25)),
                                   contraste_med=("contraste", "median"), nitidez_med=("nitidez", "median"),
                                   tamano_kb=("tamano_bytes", lambda s: s.mean() / 1024)).reindex(clases).round(1)
    res.index = [NOMBRES[c] for c in res.index]
    resol = inv.groupby(["ancho", "alto", "orientacion"]).size().sort_values(ascending=False).rename("imágenes").reset_index()
    orient = pd.crosstab(inv["clase_nombre"], inv["orientacion"])
    formatos = inv["formato"].value_counts().rename("imágenes")
    exif_cam = inv.assign(camara=inv["exif_make"].fillna("(sin EXIF)").astype(str) + " " + inv["exif_model"].fillna("").astype(str)).groupby(["camara"]).size().rename("imágenes").sort_values(ascending=False)
    n_fecha = int(inv["exif_fecha_original"].notna().sum())

    # ---- Duplicados
    tam = inv.groupby("grupo_id").size()
    cortes = [0, 1, 2, 5, 10, 25, 50, 100, 100000]
    etq = ["1", "2", "3-5", "6-10", "11-25", "26-50", "51-100", ">100"]
    dist_tam = pd.cut(tam, cortes, labels=etq).value_counts().reindex(etq).rename("grupos").rename_axis("tamaño del grupo")
    por_senal = pares.groupby("senal").size().reindex(["sha256", "phash", "embedding", "exif"], fill_value=0).rename("pares")
    n_ilegibles = len(pd.read_csv(ruta(cfg, "excluidos"))) if ruta(cfg, "excluidos").exists() else 0
    multi = inv.groupby("grupo_id")["clase"].transform("nunique").gt(1)
    n_dup_img = int((inv["tamano_grupo"] > 1).sum())

    # ---- Dificultad: vecino más cercano (de otro grupo) por embedding. No es un clasificador entrenado.
    E = np.load(ruta(cfg, "embeddings"))
    vu = cfg["descripcion"]["vecinos_umbral"]
    cix = inv["clase"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    M = pd.DataFrame(vecinos_clase(E, grupos_para(inv["id"], pares, vu["phash"], vu["coseno"]), cix, len(clases)), index=[NOMBRES[c] for c in clases],
                     columns=[NOMBRES[c] for c in clases]).round(3)
    Ec = E - E.mean(0)   # centrar: los embeddings post-ReLU son positivos y los centroides crudos salen casi idénticos
    cent = np.stack([Ec[cix == i].mean(0) for i in range(len(clases))])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    C = pd.DataFrame(cent @ cent.T, index=M.index, columns=M.columns).round(3)

    # ---- Artículo
    art = texto_articulo(cfg)
    L = []
    L.append("# Resumen de datos del Módulo 2 (conducción distractiva)\n")
    L.append("Generado por `modulo2_conduccion/src/describir.py`. Dataset: *Multi-Class Driver Behavior Image Dataset* "
             f"(Mendeley Data, DOI {cfg['fuente']['dataset_doi']}, CC BY 4.0).\n")
    L.append("## 1. Imágenes por clase y resolución\n")
    L.append(f"Total de imágenes: **{len(inv)}**. Figura: `figures/m2_distribucion_clases.png`.\n")
    t = res[["n"]].copy()
    t.loc["Total"] = len(inv)
    L.append(tabla_md(t.rename(columns={"n": "imágenes"})) + "\n")
    L.append(f"Resoluciones distintas: {len(resol)} (ancho x alto tras corregir la orientación EXIF). Las 8 más frecuentes; "
             f"las otras {max(len(resol) - 8, 0)} suman {int(resol['imágenes'].iloc[8:].sum())} imágenes:\n")
    L.append(tabla_md(resol.head(8), indice=False) + "\n")
    top = (inv["ancho"].astype(str) + "x" + inv["alto"].astype(str))
    top = top.where(top.isin(top.value_counts().index[:5]), "otras")
    rc = pd.crosstab(inv["clase_nombre"], top)
    rc["% fuera de 640x480"] = (100 * (1 - (inv["ancho"].eq(640) & inv["alto"].eq(480)).groupby(inv["clase_nombre"]).mean())).round(1)
    L.append("Resolución por clase (las 5 más frecuentes; riesgo de atajo si una clase tiene otra mezcla de resoluciones o formatos):\n")
    L.append(tabla_md(rc) + "\n")
    L.append("Formato por clase:\n")
    L.append(tabla_md(pd.crosstab(inv["clase_nombre"], inv["formato"])) + "\n")
    L.append("Orientación por clase:\n")
    L.append(tabla_md(orient) + "\n")
    L.append("Formatos de archivo:\n")
    L.append(tabla_md(formatos) + "\n")

    L.append("## 2. Cómo se construyó el conjunto según el artículo\n")
    if art is None:
        L.append("**No se obtuvo el texto del artículo** (ScienceDirect devuelve 403 y PMC exige captcha; Europe PMC no respondió). "
                 "No se rellena esta sección con suposiciones.\n")
    else:
        L.append(f"Fuente: Afridi et al. (2025), Data in Brief, DOI {cfg['articulo']['doi']} ({cfg['articulo']['pmcid']}, texto vía Europe PMC, licencia CC BY 4.0). Citas textuales:\n")
        for c in citas(art):
            L.append(f"> {c}\n")
        n_art = {CLASES_ARTICULO[m.group(1)]: int(m.group(2)) for m in re.finditer(r"(Safe Driving|Turning|Talking on the Phone|Texting on the Phone|Others): (\d+) images", art)}
        L.append("### Contraste entre el artículo y lo observado\n")
        comp = pd.DataFrame({"artículo (2.1 Dataset statistics)": pd.Series(n_art), "observado en el zip": cnt}).reindex(clases)
        comp.loc["Total"] = comp.sum()
        comp["diferencia"] = comp["observado en el zip"] - comp["artículo (2.1 Dataset statistics)"]
        comp.index = [NOMBRES.get(c, c) for c in comp.index]
        L.append(tabla_md(comp.astype("Int64")) + "\n")
        L.append("Observaciones:\n")
        r0 = resol.iloc[0]
        L.append(f"- Los conteos por clase del zip ({len(inv)} legibles + {n_ilegibles} ilegibles = {len(inv) + n_ilegibles}) coinciden con los del artículo (7286 en total): "
                 "el zip contiene el conjunto declarado, no una versión ampliada con copias aumentadas. "
                 f"Los {n_ilegibles} archivos ilegibles (rellenos de ceros) se excluyeron (`data/processed/m2_inventario_excluidos.csv`).")
        L.append(f"- El artículo declara una resolución uniforme de 400x600 píxeles; en el zip la más frecuente es {r0['ancho']}x{r0['alto']} "
                 f"({100 * r0['imágenes'] / len(inv):.1f} %) y hay {len(resol)} resoluciones distintas (incluidas fotos de teléfono de hasta 3072x4096). "
                 "El artículo tampoco menciona imágenes PNG; hay 200.")
        L.append("- El artículo describe el aumento de datos de dos formas (secciones 3.3 y 3.4): aumento *online* durante el entrenamiento y aumento almacenado en las carpetas de clase "
                 "('Extended images were stored in the same folder as their corresponding original class'). Como los conteos coinciden con el total declarado de imágenes originales y no hay sha256 repetidos, "
                 f"no hay evidencia de copias aumentadas almacenadas en el zip; sí hay muchas imágenes casi idénticas ({n_dup_img} imágenes, {100 * n_dup_img / len(inv):.1f} %, en grupos de tamaño > 1; sección 5), "
                 "coherentes con fotogramas consecutivos de las mismas sesiones.")
        L.append("- Inconsistencias del artículo: lugar (Savar en la tabla de especificaciones, Ashulia en la descripción) y repositorio declarado Zenodo (10.5281/zenodo.14908802) frente a Mendeley Data para el zip analizado.")
        L.append("- El artículo reporta 178 conductores, pero el zip no trae identificador de conductor, ángulo de cámara ni tipo de vehículo: no se puede particionar por conductor, solo por grupos de similitud.\n")

    L.append("## 3. Balance de clases\n")
    desb = cnt.max() / cnt.min()
    L.append(f"Clase mayoritaria / minoritaria = {desb:.2f}. Figuras: `figures/m2_distribucion_clases.png`, `figures/m2_distribucion_particiones.png`.\n")
    tp = tab_p.copy()
    tp["total"] = tp.sum(axis=1)
    tp.index = [NOMBRES[c] for c in tp.index]
    L.append("Imágenes por clase y partición (partición por grupos, 70/15/15):\n")
    L.append(tabla_md(tp) + "\n")

    L.append("## 4. Iluminación, contraste, nitidez, ángulo y tipo de vehículo\n")
    L.append("Figura: `figures/m2_iluminacion.png`. Medianas por clase (brillo y contraste en escala 0-255; nitidez = varianza del laplaciano; tamaño medio de archivo en KB):\n")
    L.append(tabla_md(res) + "\n")
    L.append("El ángulo de cámara y el tipo de vehículo **no tienen etiquetas** en el dataset; no se pueden cuantificar. "
             "Solo se midió lo siguiente: orientación de la imagen (sección 1) y metadatos EXIF. "
             f"Imágenes con EXIF de fecha original: {n_fecha} de {len(inv)}. Cámaras según EXIF:\n")
    L.append(tabla_md(exif_cam) + "\n")

    L.append("## 5. Duplicados, elección del umbral y verificación de fuga\n")
    eleg = json.loads(ruta(cfg, "umbral_elegido").read_text(encoding="utf-8"))
    comp_u = pd.read_csv(ruta(cfg, "comparacion_umbrales"))
    L.append("Señales: sha256 idéntico; pHash de 64 bits (DCT 32x32 -> 8x8) con distancia de Hamming mínima entre la imagen y su espejo horizontal; "
             f"similitud coseno de embeddings de {cfg['duplicados']['embedding']['modelo']} (ImageNet, congelado); y misma cámara con <= {eleg['exif_segundos']} s de diferencia EXIF. "
             "Los grupos son las componentes conexas del grafo de pares. Los grupos con más de "
             f"{100 * eleg['max_frac_grupo']:.0f} % del dataset van completos a entrenamiento; el resto se reparte por grupos con estratificación hasta 70/15/15. "
             "Figura de calibración con el umbral elegido: `figures/m2_pares_duplicados.png`.\n")
    L.append("Pares candidatos por señal (umbrales de exploración, `duplicados.*.umbral_exploracion`):\n")
    L.append(tabla_md(por_senal) + "\n")
    cr = comp_u.rename(columns={"phash": "pHash <=", "coseno": "coseno >=", "grupos": "grupos", "mayor_grupo": "mayor grupo",
                                "grupos_gigantes_a_entrenamiento": "gigantes", "imagenes_en_gigantes": "imgs en gigantes",
                                "frac_entrenamiento": "entren.", "frac_validacion": "valid.", "frac_prueba": "prueba",
                                "min_clase_val_prueba": "mín. por clase val/prueba", "error_max_clase_pp": "error máx. por clase (pp)",
                                "hamming_min_entre_particiones": "Hamming mín. entre part.", "coseno_max_entre_particiones": "coseno máx. entre part.",
                                "factible": "factible"})
    L.append("Comparación de combinaciones de umbrales (la partición se rehace con cada una; los pares cruzados se cuentan exhaustivamente bajo cada umbral `cruz_*`):\n")
    L.append(tabla_md(cr, indice=False) + "\n")
    fz = cfg["particion"]["factibilidad"]
    L.append(f"Criterios de factibilidad: validación y prueba >= {100 * fz['min_frac_val_prueba']:.0f} % del dataset cada una; cada clase con >= {fz['min_por_clase_val_prueba']} imágenes en validación y en prueba; "
             f"error por clase y partición <= {fz['max_error_clase_pp']} puntos porcentuales. Se eligió la primera combinación factible del orden de `particion.candidatos` "
             f"(de mayor a menor protección: agrupa más pares): **pHash <= {eleg['phash']}, coseno >= {eleg['coseno']}**. "
             + (f"Las combinaciones no factibles producen un grupo gigante de {int(comp_u.loc[~comp_u['factible'], 'mayor_grupo'].min())} a {int(comp_u.loc[~comp_u['factible'], 'mayor_grupo'].max())} imágenes "
                "que, al ir a entrenamiento, deja a validación y prueba por debajo de lo exigido. " if (~comp_u["factible"]).any() else "")
             +
             "Consecuencia de la elección: el mayor grupo va completo a entrenamiento, así que entrenamiento contiene una agrupación grande de escenas parecidas y validación/prueba se toman de las demás sesiones.\n")
    L.append(f"Grupos con los umbrales elegidos: {len(tam)} en total, {int((tam > 1).sum())} con más de una imagen; "
             f"{n_dup_img} imágenes pertenecen a grupos de tamaño > 1; grupos que mezclan clases: {int(inv.loc[multi, 'grupo_id'].nunique())}. "
             "Distribución del tamaño de grupo:\n")
    L.append(tabla_md(dist_tam) + "\n")
    g, a = fuga["particion_por_grupo"], fuga["particion_aleatoria_por_imagen"]
    L.append("Verificación de fuga (`figures/m2_verificacion_fuga.png`). Pares no ordenados que cruzan particiones y superan el umbral:\n")
    filas = [(f"pHash <= {eleg['phash']} (con espejo)", "pares_cruzados_phash"), (f"Embedding coseno >= {eleg['coseno']}", "pares_cruzados_embedding"),
             ("sha256 idéntico", "pares_cruzados_sha256"), ("EXIF misma ráfaga", "pares_cruzados_exif"),
             ("Imágenes de val/prueba con vecino en entrenamiento (pHash)", "imagenes_val_prueba_con_vecino_entrenamiento_phash"),
             ("Imágenes de val/prueba con vecino en entrenamiento (embedding)", "imagenes_val_prueba_con_vecino_entrenamiento_embedding")]
    tf = pd.DataFrame({"partición por grupo": [g[k_] for _, k_ in filas],
                       "partición aleatoria por imagen (80/10/10)": [a[k_] for _, k_ in filas]}, index=[f for f, _ in filas])
    L.append(tabla_md(tf) + "\n")
    L.append(f"Entre cualquier par de particiones distintas, la distancia de Hamming mínima con la partición por grupo es {g['hamming_min_entre_particiones']} y el coseno máximo {g['coseno_max_entre_particiones']:.3f}; "
             f"con la aleatoria, {a['hamming_min_entre_particiones']} y {a['coseno_max_entre_particiones']:.3f}. "
             f"Desde validación/prueba hacia entrenamiento: Hamming mínima {g['hamming_min_a_entrenamiento']} "
             f"y la similitud coseno máxima es {g['coseno_max_a_entrenamiento']:.3f}; con la partición aleatoria son {a['hamming_min_a_entrenamiento']} y {a['coseno_max_a_entrenamiento']:.3f}. "
             "La diferencia cuantifica la fuga que tendría un split ingenuo: las métricas de prueba quedarían infladas porque el modelo vería copias casi idénticas.\n")

    L.append("## 6. Hipótesis sobre la dificultad de separar las clases\n")
    L.append(f"Como indicio descriptivo (sin entrenar nada) se calculó, con embeddings ImageNet congelados, "
             f"la proporción de vecinos más cercanos (excluyendo casi duplicados: pHash <= {vu['phash']}, coseno >= {vu['coseno']}) por clase (filas: clase real; columnas: clase del vecino) y la similitud coseno entre centroides de clase (embeddings centrados):\n")
    L.append(tabla_md(M) + "\n")
    L.append(tabla_md(C) + "\n")
    L.append(generar_hipotesis(M, inv, clases, fuga, int(inv.loc[multi, "grupo_id"].nunique())))
    (res_dir / "resumen_datos.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[describir] {res_dir / 'resumen_datos.md'} y figuras en {fig_dir}")


# Explicaciones cualitativas (hipótesis sobre el contenido visual) por par de clases; las cifras se calculan en generar_hipotesis().
MOTIVOS = {
    frozenset(["escribir_telefono", "hablar_telefono"]): "en ambas el teléfono es un objeto pequeño en la mano; a baja resolución solo cambia su posición (al oído o frente al cuerpo)",
    frozenset(["conduccion_segura", "escribir_telefono"]): "al mirar el teléfono en el regazo la postura y la mirada son casi las de conducir; solo cambia la mano o el teléfono",
    frozenset(["conduccion_segura", "hablar_telefono"]): "con el teléfono pegado al oído el resto de la postura se parece a conducir con normalidad",
    frozenset(["hablar_telefono", "otros"]): "'otros' incluye gestos con la mano cerca de la cara (beber, comer, rascarse) que se parecen a llevar el teléfono al oído",
    frozenset(["escribir_telefono", "otros"]): "'otros' incluye actividades con las manos fuera del volante que se parecen a usar el teléfono",
    frozenset(["conduccion_segura", "otros"]): "'otros' es heterogénea y muchas de sus imágenes difieren poco de conducir con normalidad",
    frozenset(["conduccion_segura", "giro"]): "durante un giro el conductor mantiene las manos en el volante, como al conducir; solo cambia el giro del volante y del cuerpo",
    frozenset(["giro", "otros"]): "ambas pueden mostrar al conductor mirando hacia un lado",
    frozenset(["giro", "escribir_telefono"]): "posible parecido de postura entre ambas",
    frozenset(["giro", "hablar_telefono"]): "posible parecido de postura entre ambas",
}


def generar_hipotesis(M, inv, clases, fuga, n_grupos_multi):
    """Redacta las hipótesis a partir de las cifras (M: proporción de vecino por clase; inv: inventario con clase)."""
    inv_nombre = {v: k for k, v in NOMBRES.items()}
    L = ["Hipótesis a contrastar con los modelos (no son resultados). El vecino más cercano refleja también conductor y escena, no solo la conducta.\n"]
    diag = {c: float(M.loc[NOMBRES[c], NOMBRES[c]]) for c in clases}
    orden = sorted(clases, key=lambda c: diag[c])
    L.append(f"1. **Clase más fácil y más difícil.** Por proporción de vecinos de su misma clase, la más separable es {NOMBRES[orden[-1]]} "
             f"({100 * diag[orden[-1]]:.1f} %) y la menos separable es {NOMBRES[orden[0]]} ({100 * diag[orden[0]]:.1f} %). "
             "Hipótesis: las clases con baja proporción serán las de menor sensibilidad en los modelos.")
    L.append("2. **Confusiones esperadas** (clase real: mayores confusiones según el vecino más cercano y motivo hipotético):")
    for c in orden:
        fila = M.loc[NOMBRES[c]].drop(NOMBRES[c]).sort_values(ascending=False)
        top = [(inv_nombre[i], float(v)) for i, v in fila.head(2).items()]
        mot = MOTIVOS.get(frozenset([c, top[0][0]]), "sin motivo identificado")
        L.append(f"   - {NOMBRES[c]} ({100 * diag[c]:.1f} % de su clase): " + ", ".join(f"{NOMBRES[k]} ({100 * v:.1f} %)" for k, v in top)
                 + f". Hipótesis para el par principal: {mot}.")
    tec = inv.assign(fuera=~(inv["ancho"].eq(640) & inv["alto"].eq(480)), png=inv["formato"].eq("PNG")).groupby("clase").agg(
        fuera=("fuera", "mean"), png=("png", "mean"), brillo=("brillo", "median"))
    g_fuera, g_png, g_br = inv["ancho"].ne(640).mean(), inv["formato"].eq("PNG").mean(), inv["brillo"].median()
    c_max = tec["fuera"].idxmax()
    L.append(f"3. **Atajos técnicos.** La clase con mayor proporción de imágenes fuera de 640x480 es {NOMBRES[c_max]} ({100 * tec.loc[c_max, 'fuera']:.1f} %, "
             f"frente a {100 * (1 - (inv['ancho'].eq(640) & inv['alto'].eq(480)).mean()):.1f} % del total), con {100 * tec.loc[c_max, 'png']:.1f} % en PNG "
             f"(total {100 * g_png:.1f} %) y brillo mediano {tec.loc[c_max, 'brillo']:.1f} (total {g_br:.1f}). "
             "Hipótesis: un clasificador podría explotar la resolución, el formato o el brillo; se mitiga reescalando todo a un tamaño fijo y se mide con una regresión logística solo con metadatos.")
    tam = inv.groupby("grupo_id").size()
    L.append(f"4. **Escena y sesión.** El {100 * (inv['tamano_grupo'] > 1).mean():.1f} % de las imágenes tiene alguna casi duplicada (grupos de tamaño > 1), "
             f"el mayor grupo tiene {int(tam.max())} imágenes ({100 * tam.max() / len(inv):.1f} %) y {n_grupos_multi} grupos mezclan clases (mismo conductor y escena con conductas distintas). "
             "Hipótesis: gran parte de la señal visual es conductor y escena; una partición por imagen inflaría las métricas "
             f"(con ella habría {fuga['particion_aleatoria_por_imagen']['pares_cruzados_phash']} pares pHash cruzando particiones) y una partición por grupos dará métricas más bajas y más honestas.")
    L.append("5. **Generalización.** Todo viene de un solo lugar (Dhaka) y de pocos teléfonos según el artículo; no se espera generalizar a otras cámaras, vehículos ni países sin datos adicionales.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
