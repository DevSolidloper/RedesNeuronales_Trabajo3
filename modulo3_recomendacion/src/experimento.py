# modulo3_recomendacion/src/experimento.py
"""Comando principal único para reproducir todo el Módulo 3 (datos -> búsqueda -> 30 semillas -> evaluación)."""
import argparse
import subprocess
import sys

def correr(modulo, extra_args=None):
    cmd = [sys.executable, "-m", modulo] + (extra_args or [])
    print(f"\n>>> Ejecutando: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def main():
    parser = argparse.ArgumentParser(description="Orquestador reproducible del Módulo 3.")
    parser.add_argument("--n-semillas", type=int, default=30)
    args = parser.parse_args()

    correr("modulo3_recomendacion.src.preparar_datos")
    correr("modulo3_recomendacion.src.entrenar")
    correr("modulo3_recomendacion.src.buscar")
    correr("modulo3_recomendacion.src.semillas", ["--n-semillas", str(args.n_semillas)])
    correr("modulo3_recomendacion.src.evaluar")

if __name__ == "__main__":
    main()