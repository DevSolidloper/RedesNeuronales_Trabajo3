"""Métricas de clasificación y escritura de resultados (JSON, matriz de confusión, probabilidades por imagen)."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def evaluar(y, proba, clases):
    """y: etiquetas enteras; proba: (N, K). Devuelve exactitud, F1 macro, precisión/sensibilidad/F1 por clase y matriz."""
    pred = proba.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(clases)), zero_division=0)
    return {
        "exactitud": float(accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", labels=range(len(clases)), zero_division=0)),
        "por_clase": {c: {"precision": float(p[i]), "sensibilidad": float(r[i]), "f1": float(f[i]), "n": int(s[i])} for i, c in enumerate(clases)},
        "matriz_confusion": confusion_matrix(y, pred, labels=range(len(clases))).tolist(),
        "n": int(len(y)),
    }


def guardar_resultados(carpeta, metricas, probas, dfs, clases):
    """Escribe metricas.json, matriz_confusion_<part>.csv y probabilidades_<part>.csv (id, clase real, prob. por clase)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    for part, m in metricas.items():
        if not isinstance(m, dict) or "matriz_confusion" not in m:
            continue
        pd.DataFrame(m["matriz_confusion"], index=[f"real_{c}" for c in clases], columns=[f"pred_{c}" for c in clases]).to_csv(
            carpeta / f"matriz_confusion_{part}.csv")
        d = pd.DataFrame(probas[part], columns=[f"p_{c}" for c in clases])
        d.insert(0, "clase_real", dfs[part]["clase"].to_numpy())
        d.insert(0, "id", dfs[part]["id"].to_numpy())
        d.insert(2, "clase_predicha", [clases[i] for i in probas[part].argmax(1)])
        d.to_csv(carpeta / f"probabilidades_{part}.csv", index=False, float_format="%.5f")


def resumen_texto(nombre, m):
    return f"{nombre}: exactitud {m['exactitud']:.4f}, F1 macro {m['f1_macro']:.4f} (n={m['n']})"
