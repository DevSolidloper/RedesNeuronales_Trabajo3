"""Inferencia e interpretabilidad del Módulo 2 con el modelo guardado (lo usan evaluar.py y la aplicación web).

Grad-CAM (Selvaraju et al., 2017): para la clase c, con A^k los mapas de activación de la última etapa convolucional,
  alpha_k = promedio espacial de d y_c / d A^k,    mapa = ReLU( sum_k alpha_k A^k ),
reescalado a [0, 1] y ampliado al tamaño de la imagen de entrada.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ
from datos_imagenes import Normalizar, redimensionar
from modelos import construir


def elegir_modelo(cfg):
    """Nombre del modelo a usar: el pedido en evaluacion.modelo o, con 'auto', el de mayor F1 macro de validación."""
    pedido = cfg["evaluacion"]["modelo"]
    if pedido != "auto":
        return pedido
    mejor, mejor_f1 = None, -1.0
    for m in ("cnn_cero", "transfer"):
        f = RAIZ / cfg["rutas"]["resultados"] / m / "metricas.json"
        if f.exists() and (RAIZ / cfg["rutas"]["modelos"] / f"m2_{m}.pt").exists():
            v = json.loads(f.read_text(encoding="utf-8"))["validacion"]["f1_macro"]
            if v > mejor_f1:
                mejor, mejor_f1 = m, v
    if mejor is None:
        raise FileNotFoundError("No hay modelos guardados en modulo2_conduccion/models")
    return mejor


def cargar_modelo(cfg, nombre=None):
    """Devuelve (modelo en modo eval, checkpoint). No descarga pesos: la arquitectura se crea vacía y se cargan los guardados."""
    nombre = nombre or elegir_modelo(cfg)
    ck = torch.load(RAIZ / cfg["rutas"]["modelos"] / f"m2_{nombre}.pt", map_location="cpu", weights_only=False)
    modelo = construir(ck["config"], ck["modelo"], len(ck["clases"]), preentrenado=False)
    modelo.load_state_dict(ck["state_dict"])
    return modelo.eval(), ck


def preparar(im, ck):
    """Imagen PIL -> (arreglo uint8 LxLx3 tal como entra al modelo, tensor normalizado 1x3xLxL)."""
    e = ck["config"]["entrada"]
    relleno = tuple(int(round(255 * m)) for m in e["media"])
    arr = np.array(redimensionar(im.convert("RGB"), ck["lado"], e["modo"], relleno))
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return arr, Normalizar(e["media"], e["desviacion"])(x)


def _activaciones_y_salida(modelo, tipo, x):
    """Mapas de la última etapa convolucional (antes del pooling final) y logits."""
    if tipo == "cnn_cero":
        A = modelo.features[:-1](x)                 # hasta la última ReLU, antes del último MaxPool
        return A, modelo.cabeza(modelo.features[-1](A))
    A = x
    for b in modelo.bloques:
        A = b(A)
    return A, modelo.cabeza(modelo.pool(A).flatten(1))


def grad_cam(modelo, tipo, x, clase=None):
    """Devuelve (probabilidades (K,), mapa Grad-CAM HxW en [0,1], clase explicada)."""
    modelo.eval()
    with torch.enable_grad():
        A, logits = _activaciones_y_salida(modelo, tipo, x)
        A.retain_grad()
        c = int(logits.argmax(1)) if clase is None else int(clase)
        modelo.zero_grad(set_to_none=True)
        logits[0, c].backward()
        alpha = A.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((alpha * A).sum(1, keepdim=True))
    cam = F.interpolate(cam.detach(), size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return torch.softmax(logits.detach(), 1)[0].numpy(), cam.numpy(), c


def superponer(arr, cam, alfa=0.45):
    """Mezcla la imagen (uint8 HxWx3) con el mapa de calor (colormap jet). Devuelve uint8 HxWx3."""
    import matplotlib
    calor = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip(255 * ((1 - alfa) * arr / 255.0 + alfa * calor), 0, 255).astype(np.uint8)


def prob_alerta(proba, clases, clases_alerta):
    """Suma de las probabilidades de las clases del grupo «con alerta». proba: (K,) o (N, K)."""
    ix = [clases.index(c) for c in clases_alerta]
    return np.asarray(proba)[..., ix].sum(-1)


def umbral_alerta(cfg):
    """Umbral de alerta vigente: el fijado en la config o el elegido en validación por evaluar.py."""
    u = cfg["alertas"]["umbral"]
    if u != "auto":
        return float(u)
    f = RAIZ / cfg["rutas"]["resultados"] / "umbral_alerta.json"
    return float(json.loads(f.read_text(encoding="utf-8"))["umbral"]) if f.exists() else 0.5
