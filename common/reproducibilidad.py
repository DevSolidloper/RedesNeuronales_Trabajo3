"""Reproducibilidad: semillas fijas, conteo de parámetros y cronómetro de tiempo de cómputo."""
import os
import random
import time

import numpy as np
import torch


def fijar_semilla(semilla, determinista=True):
    """Fija la semilla de random, numpy y torch y activa los algoritmos deterministas de torch.

    La semilla se define en la configuración (no en el código) y se guarda junto a cada modelo.
    """
    semilla = int(semilla)
    os.environ["PYTHONHASHSEED"] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if determinista:
        # Variable requerida por algunas operaciones deterministas (en CPU no se usa, pero evita avisos con CUDA).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    return semilla


def contar_parametros(modelo):
    """Número de parámetros entrenables de un torch.nn.Module."""
    return int(sum(p.numel() for p in modelo.parameters() if p.requires_grad))


class Cronometro:
    """Cronómetro con etiquetas: `with crono('entrenamiento'): ...` acumula segundos en crono.tiempos."""

    def __init__(self):
        self.tiempos = {}
        self._inicio = {}

    def __call__(self, etiqueta):
        self._etiqueta = etiqueta
        return self

    def __enter__(self):
        self._inicio[self._etiqueta] = time.perf_counter()
        return self

    def __exit__(self, *exc):
        e = self._etiqueta
        self.tiempos[e] = self.tiempos.get(e, 0.0) + time.perf_counter() - self._inicio[e]
        return False
