"""Pruebas de las métricas con casos calculados a mano (incluida la máscara de objetivos inválidos)."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "modulo1_demanda" / "src"))

import metricas  # noqa: E402

# Dos rutas (0: filas 0 y 1; 1: fila 2) y H = 2. Los objetivos con mask=False tienen errores enormes a propósito.
Y = np.array([[10., 20.], [30., 40.], [5., 100.]])
YH = np.array([[12., 18.], [30., 50.], [5., 0.]])
Q = np.array([[15., 25.], [28., 45.], [6., 50.]])
M = np.array([[1, 1], [1, 0], [1, 0]], bool)
RUTA = np.array([0, 0, 1])
S = np.array([10., 10., 5.])
ESC = np.array([2.0, 1.0])


def test_pinball_a_mano():
    # e = y - q: -5 -> max(0.9*-5, -0.1*-5) = 0.5 ; 2 -> max(1.8, -0.2) = 1.8
    assert metricas.pinball(np.array([10., 30.]), np.array([15., 28.]), 0.9) == pytest.approx([0.5, 1.8])


def test_metricas_con_mascara():
    agg, por_ruta = metricas.metricas(Y, YH, Q, M, RUTA, S, ESC, 0.9)
    # Válidos: (0,0) e=-2, (0,1) e=2, (1,0) e=0, (2,0) e=0
    assert agg["n"] == 4
    assert agg["MAE"] == pytest.approx(1.0)
    assert agg["RMSE"] == pytest.approx(np.sqrt(2.0))
    assert agg["sesgo"] == pytest.approx(0.0)                   # media de (ŷ - y): (+2, -2, 0, 0)
    assert agg["cobertura_p90"] == pytest.approx(0.75)          # solo 30 > 28 queda fuera
    assert agg["pinball"] == pytest.approx((0.5 + 0.5 + 1.8 + 0.1) / 4)
    assert agg["pinball_escalado"] == pytest.approx((0.05 + 0.05 + 0.18 + 0.02) / 4)
    # Ruta 0: MAE 4/3, MASE (4/3)/2 ; ruta 1: MAE 0 -> MASE 0 ; MASE agregada = promedio de rutas = 1/3
    assert por_ruta[0]["MAE"] == pytest.approx(4 / 3)
    assert por_ruta[0]["MASE"] == pytest.approx(2 / 3)
    assert por_ruta[1]["MASE"] == pytest.approx(0.0)
    assert agg["MASE"] == pytest.approx(1 / 3)


def test_mascara_ignora_errores_enormes():
    m2 = M.copy()
    y2 = Y.copy()
    y2[2, 1] = 1e9                         # objetivo inválido: no debe cambiar nada
    a1, _ = metricas.metricas(Y, YH, Q, M, RUTA, S, ESC, 0.9)
    a2, _ = metricas.metricas(y2, YH, Q, m2, RUTA, S, ESC, 0.9)
    assert a1 == a2


def test_sin_datos_validos():
    agg, _ = metricas.metricas(Y, YH, Q, np.zeros_like(M), RUTA, S, ESC, 0.9)
    assert agg["n"] == 0 and np.isnan(agg["MAE"]) and np.isnan(agg["MASE"])


def test_por_bloque_y_por_h():
    res = metricas.metricas_completas(Y, YH, Q, M, RUTA, S, ESC, ["a", "b"], [[1, 1], [2, 2]], 0.9)
    # h = 1: válidos (0,0), (1,0), (2,0): errores 2, 0, 0
    assert res["por_h"]["1"]["MAE"] == pytest.approx(2 / 3)
    assert res["por_h"]["1"]["n"] == 3
    assert res["por_h"]["1"]["sesgo"] == pytest.approx(2 / 3)      # (12-10, 0, 0)/3
    assert res["por_h"]["2"]["sesgo"] == pytest.approx(-2.0)       # solo (0,1): 18-20
    # h = 2: solo (0,1), error 2
    assert res["por_h"]["2"]["MAE"] == pytest.approx(2.0)
    assert res["por_h"]["2"]["n"] == 1
    assert res["por_bloque"]["1-1"]["MAE"] == pytest.approx(2 / 3)
    assert res["por_bloque"]["2-2"]["MASE"] == pytest.approx(1.0)   # ruta 0: MAE 2 / escala 2 (la ruta 1 no tiene datos)
    assert set(res["por_ruta"]) == {"a", "b"}
