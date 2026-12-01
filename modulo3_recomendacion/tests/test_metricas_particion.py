"""Pruebas unitarias para verificar ausencia de fuga de datos y exactitud de métricas Top-K."""
import numpy as np
import pandas as pd

from modulo3_recomendacion.src.metricas import indice_gini, precision_recall_ndcg_usuario
from modulo3_recomendacion.src.preparar_datos import particionar_por_usuario


def test_particion_sin_fuga():
    df = pd.DataFrame({
        "UserID": [1, 1, 1, 1, 2, 2],
        "DestinationID": [10, 20, 30, 40, 10, 50],
        "Rating": [5.0, 4.0, 3.0, 5.0, 4.0, 5.0],
        "Orden": [1, 2, 3, 4, 1, 2],
    })
    res = particionar_por_usuario(df, umbral_relevancia=3, min_inter=2, semilla=42)
    train_pares = set(zip(res[res["split"] == "train"]["UserID"], res[res["split"] == "train"]["DestinationID"]))
    eval_pares = set(zip(res[res["split"] != "train"]["UserID"], res[res["split"] != "train"]["DestinationID"]))
    assert train_pares.isdisjoint(eval_pares)
    assert res[res["UserID"] == 1]["split"].tolist() == ["train", "train", "val", "test"]


def test_metricas_topk():
    p, r, ndcg = precision_recall_ndcg_usuario([10, 99, 20], {10, 20}, k=3)
    assert np.isclose(p, 2.0 / 3.0)
    assert np.isclose(r, 1.0)
    expected_ndcg = (1.0 + 1.0 / np.log2(4.0)) / (1.0 + 1.0 / np.log2(3.0))
    assert np.isclose(ndcg, expected_ndcg)
    assert np.isclose(indice_gini([10, 10, 10]), 0.0)