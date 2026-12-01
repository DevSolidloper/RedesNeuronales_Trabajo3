"""Utilidades comunes del Módulo 2: raíz del repo, configuración y rutas."""
import argparse
from pathlib import Path

import yaml

# Raíz del repositorio, resuelta a partir de este archivo (modulo2_conduccion/src/comun.py).
RAIZ = Path(__file__).resolve().parents[2]
CONFIG_POR_DEFECTO = RAIZ / "modulo2_conduccion" / "configs" / "datos.yaml"


def cargar_config(ruta_config=None):
    """Lee el YAML de configuración."""
    with open(ruta_config or CONFIG_POR_DEFECTO, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta(cfg, clave, crear=False):
    """Ruta absoluta (calculada desde la raíz del repo) de cfg['rutas'][clave]; crea la carpeta si se pide."""
    p = RAIZ / cfg["rutas"][clave]
    if crear:
        (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)
    return p


def parser(descripcion):
    p = argparse.ArgumentParser(description=descripcion)
    p.add_argument("--config", default=str(CONFIG_POR_DEFECTO), help="ruta al YAML de configuración")
    return p


def barra(i, n, prefijo="", ancho=30):
    """Barra de progreso simple en una línea."""
    f = int(ancho * i / max(n, 1))
    print(f"\r{prefijo} [{'#' * f}{'.' * (ancho - f)}] {i}/{n}", end="", flush=True)
    if i >= n:
        print()


def abrir_imagen(p):
    """Abre una imagen corrigiendo la orientación EXIF y convirtiéndola a RGB."""
    from PIL import Image, ImageOps
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def normalizar_nombre(s):
    """Minúsculas y solo caracteres alfanuméricos ('Texting Phone' -> 'textingphone')."""
    return "".join(c for c in s.lower() if c.isalnum())


def leer_inventario(cfg):
    import pandas as pd
    return pd.read_csv(ruta(cfg, "inventario"))
