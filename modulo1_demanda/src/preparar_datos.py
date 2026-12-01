"""Ejecuta el flujo completo del Módulo 1: descargar -> construir_series -> calendario -> describir.

Uso: python modulo1_demanda/src/preparar_datos.py --config modulo1_demanda/configs/datos.yaml [--sin-descarga]
"""
import argparse

import calendario
import construir_series
import descargar
import describir


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="ruta al YAML de configuración")
    ap.add_argument("--sin-descarga", action="store_true", help="reutilizar los datos ya descargados")
    a = ap.parse_args()
    arg = ["--config", a.config]
    if not a.sin_descarga:
        descargar.main(arg)
    construir_series.main(arg)
    calendario.main(arg)
    describir.main(arg)


if __name__ == "__main__":
    main()
