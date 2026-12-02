"""Une reporte/partes/*.md en reporte/informe_final.md y completa las cifras de las semillas del Módulo 2
desde modulo2_conduccion/resultados/modelos/semillas_cnn_cero.csv.   Uso: python reporte/ensamblar.py
"""
import re
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
partes = sorted((RAIZ / "reporte" / "partes").glob("[0-9]*.md"))
texto = "\n".join(p.read_text(encoding="utf-8").rstrip() + "\n" for p in partes)


def es(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


import json

import yaml

M2 = RAIZ / "modulo2_conduccion"
RES = M2 / "resultados" / "modelos"
NOMBRE = {"cnn_cero": "la red convolucional desde cero", "transfer": "la red con ajuste fino"}
CLASE = {"conduccion_segura": "Conducción segura", "giro": "Giro", "escribir_telefono": "Escribir en el teléfono",
         "hablar_telefono": "Hablar por teléfono", "otros": "Otros"}


def miles(n):
    return f"{int(n):,}".replace(",", ".")


def num(x):
    """Número pequeño con dos cifras significativas y coma decimal (0,00022)."""
    return f"{float(f'{x:.2g}'):.10f}".rstrip("0").rstrip(".").replace(".", ",")


def suav(x):
    return "sin suavizado de etiquetas" if x == 0 else f"suavizado de etiquetas de {num(x)}"


def lee(f):
    return json.loads(f.read_text(encoding="utf-8"))


def modulo2():
    """Devuelve {marca: texto} con todas las cifras del Módulo 2 tomadas de los archivos de resultados."""
    t = {}
    pres, sem, cfgs = lee(RES / "presupuesto_busqueda.json"), {}, {}
    for m in ("cnn_cero", "transfer"):
        sem[m] = pd.read_csv(RES / f"semillas_{m}.csv")
        cfgs[m] = yaml.safe_load((M2 / "configs" / f"mejor_{m}.yaml").read_text(encoding="utf-8"))
    log = lee(RES / "logistica" / "metricas.json")
    azar = lee(RES / "atajo_metadatos" / "metricas.json")["azar_estratificado_prueba"]
    ev = lee(RES / "evaluacion_final.json")
    um = lee(RES / "umbral_alerta.json")
    al = pd.read_csv(RES / "alertas_umbrales.csv")

    # configuraciones finales
    c, e = cfgs["cnn_cero"], cfgs["cnn_cero"]["entrenamiento"]
    d_cnn = (f"etapas de {', '.join(map(str, c['cnn_cero']['canales']))} canales, dropout de {es(c['cnn_cero']['dropout'], 1)}, tasa de aprendizaje de "
             f"{num(c['cnn_cero']['lr'])}, decaimiento de pesos de {num(c['entrenamiento']['weight_decay'])}, lotes de {e['batch']}, "
             f"{suav(e['suavizado_etiquetas'])}, rotación de ±{c['aumento']['rotacion_grados']:g}° y "
             f"{'borrado aleatorio con probabilidad ' + es(c['aumento']['borrado_aleatorio'], 2) if c['aumento']['borrado_aleatorio'] > 0 else 'sin borrado aleatorio'} "
             f"({miles(sem['cnn_cero']['parametros_entrenables'].iloc[0])} parámetros)")
    c, e = cfgs["transfer"], cfgs["transfer"]["entrenamiento"]
    d_tr = (f"{c['transfer']['bloques_descongelados']} bloques descongelados, tasas de aprendizaje de {num(c['transfer']['lr_base'])} en la base y "
            f"{num(c['transfer']['lr_cabeza'])} en la cabeza, dropout de {es(c['transfer']['dropout'], 1)}, decaimiento de pesos de {num(e['weight_decay'])}, "
            f"lotes de {e['batch']} y {suav(e['suavizado_etiquetas'])} "
            f"({miles(sem['transfer']['parametros_entrenables'].iloc[0])} parámetros entrenables)")
    def frase(m, d):
        p = pres[m]
        base = " (la configuración de partida)" if p["mejor_configuracion"] == 0 else ""
        return (f"probó {p['n_configuraciones']} configuraciones en {p['tiempo_pared_s']:.0f} s y eligió la número {p['mejor_configuracion']}{base}, "
                f"con F1 de validación de {es(p['mejor_f1_validacion'])}: {d}")
    t["M2_CONFIGS_FINALES"] = (f"La búsqueda de la red convolucional {frase('cnn_cero', d_cnn)}. La del ajuste fino {frase('transfer', d_tr)}. "
                               f"Las corridas finales usan hasta {cfgs['cnn_cero']['entrenamiento']['epocas']} épocas en la red convolucional y "
                               f"{cfgs['transfer']['entrenamiento']['epocas']} en el ajuste fino.")

    # tabla de comparación
    def fila_red(m, nombre):
        d = sem[m]
        f1, ac = d["prueba_f1_macro"], d["prueba_exactitud"]
        return (f"| {nombre} | {es(ac.mean())} ± {es(ac.std(ddof=1))} | {es(f1.mean())} ± {es(f1.std(ddof=1))} | {es(f1.max())} / {es(f1.min())} | "
                f"{miles(d['parametros_entrenables'].iloc[0])} | {pres[m]['n_configuraciones']} | {pres[m]['tiempo_pared_s']:.0f} s | {d['tiempo_s'].mean():.0f} s |")
    t_log = sum(log["tiempos_s"].values())
    t["M2_TABLA_COMPARACION"] = "\n".join([
        "| Modelo | Exactitud | F1 macro | F1 mejor / peor semilla | Parámetros entrenables | Configuraciones probadas | Tiempo de búsqueda | Tiempo por corrida |",
        "|---|---|---|---|---|---|---|---|",
        f"| Azar estratificado | {es(azar['exactitud'])} | {es(azar['f1_macro'])} | — | — | — | — | — |",
        f"| Regresión logística (referencia) | {es(log['prueba']['exactitud'])} | {es(log['prueba']['f1_macro'])} | — (determinista) | {miles(log['dimension_caracteristicas'] * 5 + 5)} | {len(log['busqueda_C'])} valores de $C$ | {t_log:.0f} s | {t_log:.0f} s |",
        fila_red("transfer", "Ajuste fino (MobileNetV3-Small)"), fila_red("cnn_cero", "CNN desde cero")])

    # lectura de la comparación
    med = {m: sem[m]["prueba_f1_macro"].mean() for m in sem}
    dsv = {m: sem[m]["prueba_f1_macro"].std(ddof=1) for m in sem}
    mejor = max(med, key=med.get)
    otro = "transfer" if mejor == "cnn_cero" else "cnn_cero"
    lf = log["prueba"]["f1_macro"]
    dif = med[mejor] - med[otro]
    sobre_log = [m for m in sem if med[m] - dsv[m] > lf]
    partes = [f"En promedio, {NOMBRE[mejor]} obtiene el mayor F1 macro de prueba ({es(med[mejor])} ± {es(dsv[mejor])}), seguida de {NOMBRE[otro]} "
              f"({es(med[otro])} ± {es(dsv[otro])}); la regresión logística queda en {es(lf)}."]
    if dif > max(dsv.values()):
        partes.append(f"La diferencia entre las dos redes ({es(dif)}) es mayor que la desviación entre semillas, así que el orden es consistente.")
    else:
        partes.append(f"La diferencia entre las dos redes ({es(dif)}) es menor que la desviación entre semillas, así que el orden entre ellas no es concluyente.")
    if len(sobre_log) == 2:
        partes.append("Las dos redes superan a la referencia por más de una desviación estándar.")
    elif len(sobre_log) == 1:
        partes.append(f"Solo {NOMBRE[sobre_log[0]]} supera a la referencia por más de una desviación estándar.")
    else:
        partes.append("Ninguna de las dos redes supera a la referencia por más de una desviación estándar: con estos datos, una regresión logística sobre características preentrenadas es difícil de mejorar.")
    todas = pd.concat([sem[m]["prueba_f1_macro"] for m in sem])
    rangos = {m: (sem[m]["prueba_f1_macro"].min(), sem[m]["prueba_f1_macro"].max()) for m in sem}
    amplio = max(b_ - a_ for a_, b_ in rangos.values()) > 0.05
    partes.append(f"Con la misma configuración, el F1 de prueba va de {es(rangos['cnn_cero'][0])} a {es(rangos['cnn_cero'][1])} en la red convolucional y de "
                  f"{es(rangos['transfer'][0])} a {es(rangos['transfer'][1])} en el ajuste fino según la semilla"
                  + (", de modo que una sola corrida puede dar una imagen equivocada. " if amplio else ". ") +
                  "Las 30 semillas se entrenaron en la GPU de un portátil Apple, donde las operaciones no son deterministas bit a bit; "
                  "repetir una semilla da resultados cercanos, no idénticos.")
    t["M2_LECTURA_COMPARACION"] = " ".join(partes)

    # modelo final
    fin_m = ev["modelo"]
    pc = ev["prueba"]["por_clase"]
    t["M2_FINAL_NOMBRE"] = NOMBRE[fin_m]
    t["M2_FINAL_PARAMS"] = miles(sem[fin_m]["parametros_entrenables"].iloc[0])
    t["M2_ARQ_FIG"] = f"../modulo2_conduccion/figures/m2_arquitectura_{fin_m}.png"
    t["M2_ACC"], t["M2_F1"] = es(ev["prueba"]["exactitud"]), es(ev["prueba"]["f1_macro"])
    t["M2_TABLA_CLASES"] = "\n".join(["| Clase | Precisión | Sensibilidad | F1 | n |", "|---|---|---|---|---|"] +
                                     [f"| {CLASE[k]} | {es(v['precision'])} | {es(v['sensibilidad'])} | {es(v['f1'])} | {v['n']} |" for k, v in pc.items()])
    orden = sorted(pc, key=lambda k: pc[k]["f1"])
    tel = [pc["escribir_telefono"], pc["hablar_telefono"]]
    t["M2_LECTURA_CLASES"] = (f"La clase mejor reconocida es «{CLASE[orden[-1]].lower()}» (F1 de {es(pc[orden[-1]]['f1'])}) y la más débil, «{CLASE[orden[0]].lower()}» "
                              f"(F1 de {es(pc[orden[0]]['f1'])}). En las dos clases de uso del teléfono la precisión es de {es(tel[0]['precision'], 2)} y {es(tel[1]['precision'], 2)} "
                              f"y la sensibilidad, de {es(tel[0]['sensibilidad'], 2)} y {es(tel[1]['sensibilidad'], 2)}.")
    # alertas
    u = float(ev["umbral_alerta"])
    t["M2_PREV"] = es(100 * um["prevalencia_alerta_prueba"], 1)
    t["M2_UMBRAL"] = es(u, 2)
    t["M2_FA"], t["M2_ND"] = f"{ev['en_umbral']['falsas_alarmas_por_1000']:.0f}", f"{ev['en_umbral']['distracciones_no_detectadas_por_1000']:.0f}"
    filas = ["| Umbral | Falsas alarmas por 1.000 | Distracciones no detectadas por 1.000 | Sensibilidad | Precisión |", "|---|---|---|---|---|"]
    for r in al.itertuples():
        if r.umbral in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9) or abs(r.umbral - u) < 1e-9:
            neg = "**" if abs(r.umbral - u) < 1e-9 else ""
            filas.append(f"| {neg}{es(r.umbral, 2)}{neg} | {neg}{r.falsas_alarmas_por_1000:.0f}{neg} | {neg}{r.distracciones_no_detectadas_por_1000:.0f}{neg} | {neg}{es(r.sensibilidad_alerta)}{neg} | {neg}{es(r.precision_alerta)}{neg} |")
    t["M2_TABLA_ALERTAS"] = "\n".join(filas)
    # resumen y discusión
    t["M2_MEJOR_MEDIA"], t["M2_MEJOR_RED"], t["M2_LOG_F1"] = es(med[mejor]), NOMBRE[mejor], es(lf)
    t["M2_MIN"], t["M2_MAX"] = es(sem[mejor]["prueba_f1_macro"].min(), 2), es(sem[mejor]["prueba_f1_macro"].max(), 2)
    aporta = "Aportó frente a la referencia, pero el nivel absoluto no alcanza para operar." if sobre_log else "El aporte frente a la referencia no es claro y el nivel absoluto no alcanza para operar."
    t["M2_DISCUSION"] = (f"{aporta} En promedio de 30 semillas, {NOMBRE[mejor]} obtiene un F1 macro de {es(med[mejor])} ± {es(dsv[mejor])} y {NOMBRE[otro]}, de {es(med[otro])} ± {es(dsv[otro])}, "
                         f"frente a {es(lf)} de la regresión logística, que es determinista y se ajusta en segundos. Entre semillas, la mejor red va de {t['M2_MIN']} a {t['M2_MAX']}. "
                         "Grad-CAM permite comprobar en qué regiones se apoya cada decisión, algo que la referencia no ofrece. "
                         f"Con {t['M2_FA']} falsas alarmas por cada 1.000 imágenes en el umbral elegido, el sistema no está listo para alertar en tiempo real.")
    g = RAIZ / "reporte" / "partes" / "_m2_gradcam.txt"
    if g.exists():
        t["M2_GRADCAM"] = g.read_text(encoding="utf-8").strip()
    return t


try:
    for marca, valor in modulo2().items():
        texto = texto.replace("{{" + marca + "}}", valor)
except FileNotFoundError as exc:
    print("Módulo 2: aún faltan resultados:", exc)

# Las tablas de los módulos 2 y 3 se numeran después de las del módulo 1 (que usa las tablas 2 a 6).
ini = texto.index("## 4. Módulo 2")
cabeza, cola = texto[:ini], texto[ini:]
cola = re.sub(r"Tabla (\d+)", lambda m: f"Tabla {int(m.group(1)) + 3}" if 4 <= int(m.group(1)) <= 9 else m.group(0), cola)
texto = cabeza + cola
# Las figuras se renumeran en el orden en que aparecen (las menciones "Figura N" y "Figuras N y M" se actualizan igual).
orden = re.findall(r"!\[Figura (\d+)\]", texto)
mapa = {viejo: str(i + 1) for i, viejo in enumerate(orden)}
texto = re.sub(r"(Figuras? )(\d+)( y )(\d+)", lambda m: m.group(1) + mapa.get(m.group(2), m.group(2)) + m.group(3) + mapa.get(m.group(4), m.group(4)), texto)
texto = re.sub(r"(Figura )(\d+)(?! y \d)", lambda m: m.group(1) + mapa.get(m.group(2), m.group(2)), texto)
# Enlaces del proyecto (solo los que ya existen).
enl = yaml.safe_load((RAIZ / "app" / "enlaces.yaml").read_text(encoding="utf-8"))
ETIQUETAS = [("reporte", "Entrada publicada (blog)"), ("repositorio", "Repositorio"), ("aplicacion", "Aplicación web"),
             ("video_promocional", "Video promocional"), ("videos_individuales", "Videos de contribución individual")]
lineas = []
for clave, nombre in ETIQUETAS:
    v = enl.get(clave)
    if isinstance(v, dict) and v:
        lineas.append(f"**{nombre}:** " + ", ".join(f"[{k}]({u})" for k, u in v.items()))
    elif isinstance(v, str) and v:
        lineas.append(f"**{nombre}:** <{v}>")
texto = texto.replace("{{ENLACES}}", "\\\n".join(lineas))

pendientes = re.findall(r"\{\{[A-Z0-9_]+\}\}", texto)
(RAIZ / "reporte" / "informe_final.md").write_text(texto, encoding="utf-8")
print(f"informe_final.md: {len(texto.split())} palabras, {texto.count('![Figura')} figuras, {len(set(re.findall(r'Tabla (\d+)\.', texto)))} tablas; marcas sin completar: {pendientes}")


def blog_rmd(texto):
    """Genera blog/blog_trabajo3.Rmd (para publicar en RPubs desde RStudio) con copias livianas de las figuras en blog/figuras/."""
    from PIL import Image
    blog = RAIZ / "blog"
    (blog / "figuras").mkdir(parents=True, exist_ok=True)

    def liviana(m):
        n, ruta_rel = m.group(1), m.group(2)
        origen = (RAIZ / "reporte" / ruta_rel).resolve()
        im = Image.open(origen).convert("RGB")
        im.thumbnail((1400, 1400))
        if any(k in origen.name for k in ("gradcam", "ejemplos", "pares_duplicados")):      # fotografías: JPEG
            destino = blog / "figuras" / f"fig{int(n):02d}_{origen.stem}.jpg"
            im.save(destino, quality=82, optimize=True)
        else:                                                                                # gráficas: PNG con paleta
            destino = blog / "figuras" / f"fig{int(n):02d}_{origen.stem}.png"
            im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(destino, optimize=True)
        return f"![Figura {n}](figuras/{destino.name})"

    lineas = texto.splitlines()
    titulo = lineas[0].lstrip("# ").strip()
    cuerpo = "\n".join(lineas[1:]).lstrip()
    cuerpo = re.sub(r"!\[Figura (\d+)\]\(([^)]+)\)", liviana, cuerpo)
    cuerpo = cuerpo.replace("](uso_ia.md)", "](https://github.com/sebocg10/RedesNeuronales_Trabajo3/blob/main/reporte/uso_ia.md)")
    cuerpo = cuerpo.replace("](caceria_alucinacion.md)", "](https://github.com/sebocg10/RedesNeuronales_Trabajo3/blob/main/reporte/caceria_alucinacion.md)")
    cabecera = f'''---
title: "{titulo}"
subtitle: "Trabajo 3 · Redes neuronales y algoritmos bioinspirados · UNAL Medellín · 2026-02"
output:
  html_document:
    toc: true
    toc_float: true
    number_sections: false
    theme: flatly
    self_contained: true
---

'''
    (blog / "blog_trabajo3.Rmd").write_text(cabecera + cuerpo + "\n", encoding="utf-8")
    peso = sum(f.stat().st_size for f in (blog / "figuras").iterdir()) / 1e6
    print(f"blog/blog_trabajo3.Rmd generado; figuras livianas: {peso:.1f} MB")


blog_rmd(texto)

