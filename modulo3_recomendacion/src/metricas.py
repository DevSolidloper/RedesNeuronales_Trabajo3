"""Métricas de recomendación Top-K: Precision@K, Recall@K, NDCG@K, Cobertura y Concentración (Gini/HHI)."""
import numpy as np


def precision_recall_ndcg_usuario(recomendados, relevantes, k):
    if len(relevantes) == 0:
        return None
    top_k = list(recomendados[:k])
    rel_set = set(relevantes)
    hits = [1.0 if item in rel_set else 0.0 for item in top_k]

    precision = sum(hits) / float(k)
    recall = sum(hits) / float(len(rel_set))

    dcg = sum(h / np.log2(idx + 2.0) for idx, h in enumerate(hits))
    ideal_len = min(len(rel_set), k)
    idcg = sum(1.0 / np.log2(idx + 2.0) for idx in range(ideal_len))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return precision, recall, ndcg


def indice_gini(conteos):
    arr = np.asarray(conteos, dtype=np.float64)
    if arr.size == 0 or arr.sum() == 0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    indice = np.arange(1, n + 1)
    return float((np.sum((2 * indice - n - 1) * arr)) / (n * np.sum(arr)))


def evaluar_ranking(scores_matriz, vistos_train, relevantes_eval, ks=(5, 10, 15, 20), usuarios_subset=None):
    """Evalúa métricas Top-K excluyendo los ítems ya consumidos en entrenamiento."""
    n_usuarios, n_items = scores_matriz.shape
    usuarios_eval = usuarios_subset if usuarios_subset is not None else sorted(relevantes_eval.keys())

    resultados = {}
    for k in ks:
        precs, recs, ndcgs = [], [], []
        items_recomendados_unicos = set()
        conteo_apariciones = np.zeros(n_items, dtype=np.int64)

        for u in usuarios_eval:
            rel = relevantes_eval.get(u, set())
            if not rel:
                continue
            scores = scores_matriz[u].copy()
            vistos = vistos_train.get(u, set())
            if vistos:
                scores[list(vistos)] = -np.inf

            top_k = np.argpartition(-scores, kth=min(k, n_items - 1))[:k]
            top_k = top_k[np.argsort(-scores[top_k])]

            res = precision_recall_ndcg_usuario(top_k, rel, k)
            if res is not None:
                p, r, n = res
                precs.append(p)
                recs.append(r)
                ndcgs.append(n)
                items_recomendados_unicos.update(top_k.tolist())
                conteo_apariciones[top_k] += 1

        top10_items = np.sort(conteo_apariciones)[::-1][:max(1, int(0.10 * n_items))]
        share_top10 = float(top10_items.sum() / max(1, conteo_apariciones.sum()))

        resultados[f"@{k}"] = {
            "precision": float(np.mean(precs)) if precs else 0.0,
            "recall": float(np.mean(recs)) if recs else 0.0,
            "ndcg": float(np.mean(ndcgs)) if ndcgs else 0.0,
            "cobertura": float(len(items_recomendados_unicos) / max(1, n_items)),
            "gini_concentracion": indice_gini(conteo_apariciones),
            "share_top10_destinos": share_top10,
            "n_usuarios_evaluados": len(precs),
        }
    return resultados