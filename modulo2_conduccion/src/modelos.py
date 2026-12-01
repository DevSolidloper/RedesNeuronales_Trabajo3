"""Modelos del Módulo 2: CNN desde cero (cnn_cero) y transfer learning con redes livianas preentrenadas (transfer)."""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ


class CNNCero(nn.Module):
    """Bloques [conv-BN-ReLU] x convs_por_etapa + MaxPool por etapa, global average pooling, dropout y capa lineal."""

    def __init__(self, n_clases, canales, ancho_mult=1.0, convs_por_etapa=1, kernel=3, dropout=0.3):
        super().__init__()
        capas, c_in = [], 3
        for c in canales:
            c = max(8, int(round(c * ancho_mult)))
            for _ in range(convs_por_etapa):
                capas += [nn.Conv2d(c_in, c, kernel, padding=kernel // 2, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
                c_in = c
            capas.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*capas)
        self.cabeza = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_clases))

    def forward(self, x):
        return self.cabeza(self.features(x))


# Pesos ImageNet de torchvision (se descargan una vez a la caché configurada)
_PESOS = {
    "mobilenet_v3_small": (torchvision.models.mobilenet_v3_small, "MobileNet_V3_Small_Weights"),
    "mobilenet_v3_large": (torchvision.models.mobilenet_v3_large, "MobileNet_V3_Large_Weights"),
    "efficientnet_b0": (torchvision.models.efficientnet_b0, "EfficientNet_B0_Weights"),
    "resnet18": (torchvision.models.resnet18, "ResNet_18_Weights" if hasattr(torchvision.models, "ResNet_18_Weights") else "ResNet18_Weights"),
}


def fijar_cache_pesos(cfg):
    torch.hub.set_dir(str(RAIZ / cfg["rutas"]["cache_pesos"]))


def base_preentrenada(nombre, preentrenado=True):
    """Devuelve (extractor de características -> vector, lista de bloques, dimensión del vector).

    - mobilenet/efficientnet: bloques = model.features (módulos secuenciales); el pooling global va después.
    - resnet18: bloques = [stem, layer1..layer4].
    """
    fn, nombre_pesos = _PESOS[nombre]
    pesos = getattr(torchvision.models, nombre_pesos).IMAGENET1K_V1 if preentrenado else None
    m = fn(weights=pesos)
    if nombre == "resnet18":
        bloques = [nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool), m.layer1, m.layer2, m.layer3, m.layer4]
        dim = m.fc.in_features
    else:
        bloques = list(m.features.children())
        dim = {"mobilenet_v3_small": 576, "mobilenet_v3_large": 960, "efficientnet_b0": 1280}[nombre]
    return bloques, dim


class ModeloTransfer(nn.Module):
    """Base preentrenada + cabeza (GAP, dropout, lineal). Los bloques congelados quedan en modo eval (BatchNorm incluido)."""

    def __init__(self, nombre, n_clases, bloques_descongelados, dropout, preentrenado=True):
        super().__init__()
        bloques, dim = base_preentrenada(nombre, preentrenado)
        self.bloques = nn.ModuleList(bloques)
        k = min(bloques_descongelados, len(bloques))
        self.n_congelados = len(bloques) - k
        for i, b in enumerate(self.bloques):
            for p in b.parameters():
                p.requires_grad = i >= self.n_congelados
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.cabeza = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_clases))
        self.dim = dim

    def train(self, mode=True):
        super().train(mode)
        for i, b in enumerate(self.bloques):
            if i < self.n_congelados:
                b.eval()        # BatchNorm (estadísticas) y dropout/estocasticidad de los bloques congelados en eval
        return self

    def caracteristicas(self, x):
        for b in self.bloques:
            x = b(x)
        return self.pool(x).flatten(1)

    def forward(self, x):
        return self.cabeza(self.caracteristicas(x))

    def grupos_parametros(self, lr_base, lr_cabeza, wd):
        base = [p for b in self.bloques for p in b.parameters() if p.requires_grad]
        g = [{"params": list(self.cabeza.parameters()), "lr": lr_cabeza, "weight_decay": wd}]
        if base:
            g.append({"params": base, "lr": lr_base, "weight_decay": wd})
        return g


def construir(cfg, nombre, n_clases, preentrenado=True, lado=None):
    """Crea el modelo 'cnn_cero' o 'transfer' según la config (la CNN ignora `preentrenado`)."""
    if nombre == "cnn_cero":
        c = cfg["cnn_cero"]
        return CNNCero(n_clases, c["canales"], c["ancho_mult"], c["convs_por_etapa"], c["kernel"], c["dropout"])
    if nombre == "transfer":
        t = cfg["transfer"]
        if preentrenado:
            fijar_cache_pesos(cfg)
        return ModeloTransfer(t["base"], n_clases, t["bloques_descongelados"], t["dropout"], preentrenado)
    raise ValueError(nombre)
