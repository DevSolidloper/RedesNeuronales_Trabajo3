"""Pruebas de la construcción de muestras: imputación causal, rezago anual, máscara y ausencia de fuga."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "modulo1_demanda" / "src"))

import comun  # noqa: E402
import datos_modelo as dm  # noqa: E402


def test_imputar_serie():
    y = np.array([1., 2., np.nan, np.nan, 5., 6., 7., 8., np.nan, 10.])
    valido = ~np.isnan(y)
    imp, dep, fb = dm._imputar_serie(np.nan_to_num(y), valido, 99.0, 7, 7)
    assert imp[2:4] == pytest.approx([3., 4.])       # interpolación lineal
    assert list(dep[2:4]) == [4, 4]                  # dependen del día 4
    assert imp[8] == pytest.approx(9.0)              # hueco de 1 día
    # fallback causal: mismo día de la semana anterior (a partir del día 7) o la escala si no hay
    assert fb[2] == 99.0 and fb[8] == fb[1] == 2.0


def test_hueco_largo_usa_dia_semana_anterior():
    y = np.array([float(i) for i in range(20)])
    valido = np.ones(20, bool)
    valido[10:] = False
    imp, dep, fb = dm._imputar_serie(y, valido, 0.0, 7, 7)      # hueco hasta el final: sin extremo derecho
    assert imp[10] == y[3] and imp[17] == y[3]                  # copia de 7 en 7 días
    assert (dep[10:] == np.arange(10, 20)).all()


@pytest.fixture(scope="module")
def datos():
    cfg = comun.cargar_config(RAIZ / "modulo1_demanda" / "configs" / "modelos.yaml")
    return dm.cargar_datos(cfg)


def test_sin_fuga_en_todas_las_particiones(datos):
    # construir_muestras contiene los asserts de fuga (historia <= t, objetivos dentro de la partición)
    m = dm.todas_las_muestras(datos)
    for nombre, mu in m.items():
        assert len(mu) > 0, nombre
        a, b = datos.particiones[nombre]
        fut = mu.origen[:, None] + np.arange(1, datos.cfg["muestras"]["horizonte"] + 1)[None, :]
        assert fut.min() >= a and fut.max() <= b


def test_entrenamiento_solo_dentro_de_entrenamiento(datos):
    a, b = datos.particiones["entrenamiento"]
    H = datos.cfg["muestras"]["horizonte"]
    t = dm.origenes_particion(datos, "entrenamiento")
    assert t.min() + 1 >= a and t.max() + H <= b


def test_prueba_fuera_de_tiempo_salta_meses_incompletos(datos):
    L = datos.cfg["muestras"]["ventana_dias"]
    for t in dm.origenes_particion(datos, "prueba_fuera_de_tiempo"):
        assert not datos.incompleto[t - L + 1:t + 1].any()


def test_rezago_anual_y_mascara(datos):
    m = dm.construir_muestras(datos, dm.origenes_particion(datos, "prueba")[:3], "prueba")
    lag_d = datos.cfg["muestras"]["rezago_anual_dias"]
    for i in range(len(m)):
        r, t = m.ruta[i], m.origen[i]
        for h in range(m.y.shape[1]):
            d = t + 1 + h
            j = d - lag_d
            disp = datos.valido[r, j]
            assert m.lag[i, h, 1] == float(disp)
            if disp:
                assert m.lag[i, h, 0] == pytest.approx(datos.y_obs[r, j] / datos.escala[r], rel=1e-5)
            assert m.mask[i, h] == datos.valido[r, d]


def test_aplanar_dimensiones(datos):
    m = dm.construir_muestras(datos, dm.origenes_particion(datos, "validacion")[:2], "validacion")
    L, H, C = (datos.cfg["muestras"]["ventana_dias"], datos.cfg["muestras"]["horizonte"], len(datos.columnas_calendario))
    assert dm.aplanar(m).shape == (len(m), 2 * L + L * C + H * C + 2 * H)
    assert dm.aplanar(m, len(datos.rutas)).shape[1] == 2 * L + L * C + H * C + 2 * H + len(datos.rutas)
