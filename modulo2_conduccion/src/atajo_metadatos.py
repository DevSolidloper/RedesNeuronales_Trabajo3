"""Atajo por metadatos: regresión logística SOLO con metadatos de la imagen (sin ver su contenido) en la misma partición.

Si su exactitud/F1 macro está claramente por encima del azar, el dataset tiene un atajo (resolución, formato, brillo...)
que un clasificador podría explotar sin mirar la conducta.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ
from datos_imagenes import argumentos, cargar_configs, tabla_datos
from metricas import evaluar, guardar_resultados, resumen_texto

sys.path.insert(0, str(RAIZ))
from common.reproducibilidad import fijar_semilla  # noqa: E402

COLUMNAS = ["relacion_aspecto", "ancho_original", "alto_original", "es_png", "brillo", "contraste", "log_nitidez"]


def matriz_metadatos(df):
    return np.column_stack([
        df["ancho"] / df["alto"], df["ancho"], df["alto"], (df["formato"] == "PNG").astype(float),
        df["brillo"], df["contraste"], np.log10(df["nitidez"].clip(lower=1e-3)),
    ]).astype(float)


def main():
    args = argumentos(__doc__).parse_args()
    cfg, cfg_datos = cargar_configs(args)
    fijar_semilla(cfg["comun"]["semilla"], cfg["comun"]["determinista"])
    clases = cfg_datos["clases"]["orden"]
    df = tabla_datos(cfg_datos)
    idx = {c: i for i, c in enumerate(clases)}
    part = {p: df[df["particion"] == p].reset_index(drop=True) for p in ("entrenamiento", "validacion", "prueba")}
    X = {p: matriz_metadatos(d) for p, d in part.items()}
    y = {p: d["clase"].map(idx).to_numpy() for p, d in part.items()}
    esc = StandardScaler().fit(X["entrenamiento"])
    Xs = {p: esc.transform(v) for p, v in X.items()}
    mejor, busqueda = None, []
    for C in cfg["metadatos"]["C"]:
        clf = LogisticRegression(C=C, max_iter=cfg["metadatos"]["max_iter"]).fit(Xs["entrenamiento"], y["entrenamiento"])
        m = evaluar(y["validacion"], clf.predict_proba(Xs["validacion"]), clases)
        busqueda.append({"C": C, "val_f1_macro": m["f1_macro"]})
        if mejor is None or m["f1_macro"] > mejor[0]:
            mejor = (m["f1_macro"], C, clf)
    _, C, clf = mejor
    probas = {p: clf.predict_proba(Xs[p]) for p in Xs}
    metricas = {p: evaluar(y[p], probas[p], clases) for p in probas}
    # Azar: adivinar según la frecuencia de clases de entrenamiento (muestreo con semilla) y clase mayoritaria
    azar = {}
    for est in ("stratified", "most_frequent"):
        d = DummyClassifier(strategy=est, random_state=cfg["comun"]["semilla"]).fit(Xs["entrenamiento"], y["entrenamiento"])
        azar[est] = evaluar(y["prueba"], d.predict_proba(Xs["prueba"]), clases)
    frec = np.bincount(y["entrenamiento"], minlength=len(clases)) / len(y["entrenamiento"])
    metricas.update({"C_elegido": C, "busqueda_C": busqueda, "columnas": COLUMNAS,
                     "coeficientes": {c: dict(zip(COLUMNAS, map(float, clf.coef_[i]))) for i, c in enumerate(clases)},
                     "azar_estratificado_prueba": {"exactitud": azar["stratified"]["exactitud"], "f1_macro": azar["stratified"]["f1_macro"]},
                     "azar_clase_mayoritaria_prueba": {"exactitud": azar["most_frequent"]["exactitud"], "f1_macro": azar["most_frequent"]["f1_macro"]},
                     "azar_teorico_exactitud": float((frec ** 2).sum()), "azar_teorico_f1_macro": 1.0 / len(clases)})
    guardar_resultados(RAIZ / cfg["rutas"]["resultados"] / "atajo_metadatos", metricas, probas, part, clases)
    print(f"[atajo_metadatos] C={C}")
    for p in ("validacion", "prueba"):
        print("[atajo_metadatos] " + resumen_texto(p, metricas[p]))
    print(f"[atajo_metadatos] azar estratificado (prueba): exactitud {azar['stratified']['exactitud']:.4f}, F1 macro {azar['stratified']['f1_macro']:.4f}; "
          f"teórico: {(frec ** 2).sum():.4f} / {1 / len(clases):.4f}; clase mayoritaria: exactitud {azar['most_frequent']['exactitud']:.4f}")


if __name__ == "__main__":
    main()
