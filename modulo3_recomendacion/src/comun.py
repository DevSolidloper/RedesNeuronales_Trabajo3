"""Utilidades compartidas del Módulo 3: rutas, serialización y configuración visual."""
import json
from pathlib import Path

import matplotlib
try:
    matplotlib.use("Agg")
    import matplotlib.backends.backend_agg  # noqa: F401
    EXT_FIG = ".png"
except ImportError:
    matplotlib.use("svg")
    EXT_FIG = ".svg"
import matplotlib.pyplot as plt


def asegurar_directorios(cfg_datos):
    rutas = cfg_datos["rutas"]
    for clave in ("processed_dir", "models_dir", "figures_dir", "resultados_dir"):
        Path(rutas[clave]).mkdir(parents=True, exist_ok=True)


def guardar_json(obj, ruta):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def cargar_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def configurar_estilo_graficas():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })