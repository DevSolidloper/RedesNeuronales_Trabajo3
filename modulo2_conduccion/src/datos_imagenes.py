"""Datos de imágenes del Módulo 2: Dataset de PyTorch sobre las imágenes procesadas y m2_particion.csv, redimensionado
cuadrado (letterbox / recorte / deformar), normalización ImageNet y aumento de datos por lote.

Las imágenes (ya reducidas a 320 px) se cargan una vez en RAM como uint8 al tamaño final; el aumento se aplica por lote
con operaciones vectorizadas de torch (rotación/zoom/traslación/volteo con grid_sample, brillo/contraste/saturación).
"""
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ, cargar_config, ruta

sys.path.insert(0, str(RAIZ))
from common.configuracion import agregar_argumentos, cargar_con_sets  # noqa: E402

CONFIG_MODELOS = "modulo2_conduccion/configs/modelos.yaml"
PARTICIONES = ["entrenamiento", "validacion", "prueba"]


def cargar_configs(args):
    """Devuelve (cfg de modelos con --set aplicados, cfg de datos). Las rutas de --config son relativas a la raíz."""
    p = Path(args.config)
    cfg = cargar_con_sets(p if p.is_absolute() else RAIZ / p, args.sets)
    cfg_datos = cargar_config(RAIZ / cfg["rutas"]["datos_config"])
    return cfg, cfg_datos


def argumentos(descripcion):
    import argparse
    ap = argparse.ArgumentParser(description=descripcion)
    agregar_argumentos(ap, CONFIG_MODELOS)
    return ap


# ------------------------------------------------------------------------------------ redimensionado
def redimensionar(im, lado, modo, relleno):
    """Imagen PIL RGB -> arreglo uint8 (lado, lado, 3) según el modo de la config."""
    w, h = im.size
    if modo == "letterbox":
        s = lado / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        im = im.resize((nw, nh), Image.BICUBIC)
        lienzo = Image.new("RGB", (lado, lado), relleno)
        lienzo.paste(im, ((lado - nw) // 2, (lado - nh) // 2))
        return np.asarray(lienzo)
    if modo == "recorte_central":
        s = lado / min(w, h)
        nw, nh = max(lado, round(w * s)), max(lado, round(h * s))
        im = im.resize((nw, nh), Image.BICUBIC)
        x0, y0 = (nw - lado) // 2, (nh - lado) // 2
        return np.asarray(im.crop((x0, y0, x0 + lado, y0 + lado)))
    if modo == "deformar":
        return np.asarray(im.resize((lado, lado), Image.BICUBIC))
    raise ValueError(f"entrada.modo desconocido: {modo}")


class ImagenesDataset(Dataset):
    """Dataset en memoria: devuelve (tensor uint8 3xLxL, etiqueta, índice). El dataframe `df` conserva id, clase, etc."""

    def __init__(self, df, cfg, cfg_datos, lado, hilos=8):
        self.df = df.reset_index(drop=True)
        clases = cfg_datos["clases"]["orden"]
        self.clases = clases
        self.y = torch.as_tensor(self.df["clase"].map({c: i for i, c in enumerate(clases)}).to_numpy(), dtype=torch.long)
        base = ruta(cfg_datos, "procesado")
        modo = cfg["entrada"]["modo"]
        relleno = tuple(int(round(255 * m)) for m in cfg["entrada"]["media"])

        def cargar(p):
            with Image.open(base / p) as im:
                return redimensionar(im.convert("RGB"), lado, modo, relleno)

        with ThreadPoolExecutor(hilos) as ex:
            arr = np.stack(list(ex.map(cargar, self.df["ruta_procesada"])))
        self.x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()   # N,3,L,L uint8

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i], i


def tabla_datos(cfg_datos):
    """Inventario unido con la partición (una fila por imagen)."""
    inv = pd.read_csv(ruta(cfg_datos, "inventario"))
    part = pd.read_csv(ruta(cfg_datos, "particion"))[["id", "particion"]]
    return inv.merge(part, on="id", how="inner", validate="one_to_one")


def cargar_particiones(cfg, cfg_datos, lado, particiones=PARTICIONES, max_por_particion=None, semilla=0):
    """Dict partición -> ImagenesDataset. `max_por_particion` toma un subconjunto aleatorio (para la demo)."""
    df = tabla_datos(cfg_datos)
    out = {}
    for p in particiones:
        sub = df[df["particion"] == p]
        if max_por_particion and len(sub) > max_por_particion:
            sub = sub.sample(max_por_particion, random_state=semilla)
        out[p] = ImagenesDataset(sub, cfg, cfg_datos, lado, cfg["comun"]["hilos"])
    return out


# ------------------------------------------------------------------------------------ normalización y aumento
class Normalizar(torch.nn.Module):
    """uint8 (B,3,H,W) -> float normalizado con media y desviación ImageNet."""

    def __init__(self, media, desviacion):
        super().__init__()
        self.register_buffer("m", torch.tensor(media).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor(desviacion).view(1, 3, 1, 1))

    def forward(self, x):
        return (x.float() / 255.0 - self.m) / self.s


class AumentoLote(torch.nn.Module):
    """Aumento aleatorio por lote sobre uint8; devuelve el lote normalizado. Parámetros en cfg['aumento']."""

    def __init__(self, cfg):
        super().__init__()
        self.a = cfg["aumento"]
        self.norm = Normalizar(cfg["entrada"]["media"], cfg["entrada"]["desviacion"])

    def forward(self, x):
        a, B = self.a, x.shape[0]
        x = x.float() / 255.0
        u = lambda lo, hi: torch.empty(B, 1, 1, 1).uniform_(lo, hi)   # noqa: E731
        # Color (en [0,1])
        if a["brillo"] > 0:
            x = x * u(1 - a["brillo"], 1 + a["brillo"])
        gris = x.mean(dim=(1, 2, 3), keepdim=True)
        if a["contraste"] > 0:
            x = (x - gris) * u(1 - a["contraste"], 1 + a["contraste"]) + gris
        if a["saturacion"] > 0:
            g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
            x = (x - g) * u(1 - a["saturacion"], 1 + a["saturacion"]) + g
        x = x.clamp(0, 1)
        x = (x - self.norm.m) / self.norm.s                           # en el espacio normalizado, el relleno 0 = color medio
        # Geometría: rotación, zoom, traslación y volteo con una sola transformación afín
        ang = u(-a["rotacion_grados"], a["rotacion_grados"]).view(B) * math.pi / 180
        esc = u(a["escala"][0], a["escala"][1]).view(B)
        tx = u(-a["traslacion"], a["traslacion"]).view(B) * 2
        ty = u(-a["traslacion"], a["traslacion"]).view(B) * 2
        flip = (torch.rand(B) < a["volteo_horizontal"]).float() * -2 + 1   # -1 voltea
        cos, sin = torch.cos(ang) / esc, torch.sin(ang) / esc
        theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        # Borrado aleatorio
        if a["borrado_aleatorio"] > 0:
            H, W = x.shape[-2:]
            for i in np.nonzero((torch.rand(B) < a["borrado_aleatorio"]).numpy())[0]:
                area = np.random.uniform(0.02, 0.15) * H * W
                r = np.random.uniform(0.3, 3.3)
                h, w = min(H, int(round(math.sqrt(area * r)))), min(W, int(round(math.sqrt(area / r))))
                y0, x0 = np.random.randint(0, H - h + 1), np.random.randint(0, W - w + 1)
                x[i, :, y0:y0 + h, x0:x0 + w] = 0
        return x
