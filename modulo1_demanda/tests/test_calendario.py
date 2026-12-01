"""Pruebas del calendario: Pascua, festivos 2023 (derivados a mano de la Ley 51 de 1983) y banderas."""
import sys
from datetime import date
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "modulo1_demanda" / "src"))

import calendario  # noqa: E402
import comun  # noqa: E402

CFG = comun.cargar_config(RAIZ / "modulo1_demanda" / "configs" / "calendario.yaml")


@pytest.mark.parametrize("anio,esperada", [
    (2021, date(2021, 4, 4)), (2022, date(2022, 4, 17)), (2023, date(2023, 4, 9)),
    (2024, date(2024, 3, 31)), (2025, date(2025, 4, 20)), (2026, date(2026, 4, 5))])
def test_pascua(anio, esperada):
    assert calendario.pascua(anio) == esperada


def test_festivos_2023():
    esperados = {date(2023, m, d) for m, d in [
        (1, 1), (1, 9), (3, 20), (4, 6), (4, 7), (5, 1), (5, 22), (6, 12), (6, 19), (7, 3), (7, 20), (8, 7),
        (8, 21), (10, 16), (11, 6), (11, 13), (12, 8), (12, 25)]}
    assert len(esperados) == 18
    assert set(calendario.festivos_anio(2023, CFG)) == esperados


def test_traslado_lunes():
    assert calendario.lunes_siguiente(date(2023, 1, 9)) == date(2023, 1, 9)    # lunes se queda
    assert calendario.lunes_siguiente(date(2023, 3, 19)) == date(2023, 3, 20)  # domingo -> lunes
    assert calendario.lunes_siguiente(date(2023, 6, 29)) == date(2023, 7, 3)   # jueves -> lunes


@pytest.fixture(scope="module")
def cal():
    return calendario.construir_calendario(CFG).set_index("fecha")


def test_cobertura(cal):
    assert len(cal) == 2191
    assert str(cal.index.min().date()) == "2021-01-01" and str(cal.index.max().date()) == "2026-12-31"
    assert cal.index.is_unique


def test_banderas_2023(cal):
    c23 = cal.loc["2023"]
    assert c23.loc["2023-04-02":"2023-04-09", "semana_santa"].all() and c23["semana_santa"].sum() == 8
    assert c23.loc["2023-04-06":"2023-04-07", "es_jueves_o_viernes_santo"].all()
    assert c23["es_jueves_o_viernes_santo"].sum() == 2
    # Puente del lunes festivo 21 de agosto
    assert c23.loc["2023-08-19":"2023-08-21", "es_puente"].all()
    assert c23.loc["2023-08-18", "vispera_puente"]
    assert not c23.loc["2023-08-25", "vispera_puente"]
    assert c23.loc["2023-12-24", "dia_antes_festivo"] and c23.loc["2023-12-26", "dia_despues_festivo"]
    # Receso escolar de octubre 2023 (Decreto 1373 de 2007): lunes a viernes de la semana anterior al festivo del lunes 16
    dias = c23.index[c23["receso_escolar_octubre"]].strftime("%Y-%m-%d").tolist()
    assert dias == ["2023-10-09", "2023-10-10", "2023-10-11", "2023-10-12", "2023-10-13"]
    assert c23.loc["2023-12-20", "temporada_fin_de_anio"] and c23.loc["2023-01-10", "temporada_fin_de_anio"]
    assert not c23.loc["2023-11-30", "temporada_fin_de_anio"]
    assert c23.loc["2023-07-02", "dia_semana"] == 6 and c23.loc["2023-07-02", "es_fin_de_semana"]
