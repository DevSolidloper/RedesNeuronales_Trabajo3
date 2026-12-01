"""Diagnóstico del pipeline de modelos: --paso {lote, pesos, logistica}.

- lote: figura con 16 imágenes tal como entran a los modelos (entrenamiento con aumento y validación sin aumento).
- pesos: comprueba que se cargan los pesos ImageNet (predicción de la red completa, diferencia con inicialización
  aleatoria, normalización idéntica a weights.transforms(), características desde el punto correcto).
- logistica: compara bases congeladas y tamaños con regresión logística estandarizada y rejilla amplia de C.
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ, ruta
from datos_imagenes import AumentoLote, Normalizar, argumentos, cargar_configs, cargar_particiones, redimensionar, tabla_datos
from entrenar import extraer
from metricas import evaluar
from modelos import _PESOS, ModeloTransfer, fijar_cache_pesos

sys.path.insert(0, str(RAIZ))
from common.reproducibilidad import fijar_semilla  # noqa: E402


def desnormalizar(x, cfg):
    m = torch.tensor(cfg["entrada"]["media"]).view(1, 3, 1, 1)
    s = torch.tensor(cfg["entrada"]["desviacion"]).view(1, 3, 1, 1)
    return (x * s + m).clamp(0, 1)


def paso_lote(cfg, cfg_datos, lado):
    datos = cargar_particiones(cfg, cfg_datos, lado, ["entrenamiento", "validacion"], max_por_particion=600, semilla=cfg["comun"]["semilla"])
    g = torch.Generator().manual_seed(1)
    fig, ejes = plt.subplots(1, 2, figsize=(14, 7.4))
    for ax, (nombre, con_aug) in zip(ejes, [("entrenamiento", True), ("validacion", False)]):
        ds = datos[nombre]
        ix = torch.randperm(len(ds), generator=g)[:16]
        x = ds.x[ix]
        if con_aug:
            x = AumentoLote(cfg)(x)
        else:
            x = Normalizar(cfg["entrada"]["media"], cfg["entrada"]["desviacion"])(x)
        im = desnormalizar(x, cfg)
        cuadro = torch.cat([torch.cat(list(im[r * 4:(r + 1) * 4]), dim=2) for r in range(4)], dim=1)
        ax.imshow(cuadro.permute(1, 2, 0).numpy())
        ax.set_title(f"{nombre} {'CON aumento' if con_aug else 'sin aumento'} ({lado} px, {cfg['entrada']['modo']})")
        ax.axis("off")
        print(f"  {nombre}: etiquetas de las 16 imágenes: {[ds.clases[i] for i in ds.y[ix].tolist()]}")
    f = ruta(cfg_datos, "figuras") / "m2_diag_lote.png"
    fig.tight_layout()
    fig.savefig(f, dpi=110)
    plt.close(fig)
    print(f"[diagnostico] figura {f}")


def paso_pesos(cfg, cfg_datos):
    fijar_cache_pesos(cfg)
    df = tabla_datos(cfg_datos).sample(4, random_state=3)
    base = ruta(cfg_datos, "procesado")
    for nombre in ("mobilenet_v3_large", "resnet18", "efficientnet_b0"):
        fn, nw = _PESOS[nombre]
        W = getattr(torchvision.models, nw).IMAGENET1K_V1
        m = fn(weights=W).eval()
        torch.manual_seed(0)
        alea = fn(weights=None).eval()
        dif = np.mean([(a - b).abs().mean().item() for a, b in zip(m.parameters(), alea.parameters())])
        tf = W.transforms()
        print(f"[{nombre}] media/desv. de weights.transforms(): {tf.mean} {tf.std}; tamaño/recorte {tf.resize_size}/{tf.crop_size}; "
              f"la config usa {cfg['entrada']['media']} {cfg['entrada']['desviacion']} -> "
              f"{'IGUAL' if np.allclose(tf.mean, cfg['entrada']['media']) and np.allclose(tf.std, cfg['entrada']['desviacion']) else 'DIFERENTE'}")
        print(f"  diferencia media absoluta de parámetros pesos-ImageNet vs aleatorio: {dif:.4f}")
        cat = W.meta["categories"]
        with torch.no_grad():
            for _, r in df.head(3).iterrows():
                im = Image.open(base / r["ruta_procesada"]).convert("RGB")
                p_pre = torch.softmax(m(tf(im).unsqueeze(0)), 1)[0]
                p_ale = torch.softmax(alea(tf(im).unsqueeze(0)), 1)[0]
                top = p_pre.topk(3)
                print(f"  {r['id']}: preentrenada top3 " + ", ".join(f"{cat[i]} ({p:.2f})" for p, i in zip(top.values, top.indices))
                      + f" | aleatoria: confianza máx {p_ale.max():.3f}")
        # Características: ModeloTransfer vs la ruta de torchvision (pooling global, antes del clasificador)
        x = torch.randn(2, 3, 160, 160)
        mt = ModeloTransfer(nombre, 5, 0, 0.0).eval()
        with torch.no_grad():
            propio = mt.caracteristicas(x)
            if nombre == "resnet18":
                ref = torch.flatten(m.avgpool(m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))))), 1)
            else:
                ref = torch.flatten(m.avgpool(m.features(x)), 1)
        print(f"  características: dimensión {tuple(propio.shape)}; máxima diferencia con la ruta de torchvision {float((propio - ref).abs().max()):.2e}; "
              f"modo eval={not mt.training}; requiere grad en la base: {any(p.requires_grad for b in mt.bloques for p in b.parameters())}")
        # Mismas imágenes por mi pipeline (letterbox a 224 + Normalizar) vs. la transformación oficial: diferencia de predicción
        r = df.iloc[0]
        im = Image.open(base / r["ruta_procesada"]).convert("RGB")
        mio = torch.from_numpy(redimensionar(im, 224, "letterbox", (124, 116, 104))).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(m(Normalizar(cfg["entrada"]["media"], cfg["entrada"]["desviacion"])(mio)), 1)[0]
        top = p.topk(3)
        print(f"  mi pipeline (letterbox 224 + normalización): top3 " + ", ".join(f"{cat[i]} ({v:.2f})" for v, i in zip(top.values, top.indices)))


def paso_logistica(cfg, cfg_datos, bases, lados, Cs):
    fijar_cache_pesos(cfg)
    cache = RAIZ / cfg["rutas"]["cache_pesos"] / "caracteristicas"
    cache.mkdir(parents=True, exist_ok=True)
    norm = Normalizar(cfg["entrada"]["media"], cfg["entrada"]["desviacion"])
    clases = cfg_datos["clases"]["orden"]
    filas = []
    for lado in lados:
        datos = None
        for base in bases:
            arch = cache / f"{base}_{lado}_{cfg['entrada']['modo']}.npz"
            if arch.exists():
                z = np.load(arch)
                carac = {p: z[p] for p in ("entrenamiento", "validacion", "prueba")}
                y = {p: z["y_" + p] for p in carac}
            else:
                if datos is None:
                    datos = cargar_particiones(cfg, cfg_datos, lado)
                t0 = time.perf_counter()
                m = ModeloTransfer(base, 5, 0, 0.0)
                carac = {p: extraer(m, ds, norm, 64) for p, ds in datos.items()}
                y = {p: ds.y.numpy() for p, ds in datos.items()}
                np.savez(arch, **carac, **{"y_" + p: v for p, v in y.items()})
                print(f"  extraídas {base}@{lado}: {carac['entrenamiento'].shape[1]} dim, {time.perf_counter() - t0:.0f}s", flush=True)
            esc = StandardScaler().fit(carac["entrenamiento"])
            X = {p: esc.transform(v) for p, v in carac.items()}
            mejor = None
            for C in Cs:
                clf = LogisticRegression(C=C, max_iter=cfg["logistica"]["max_iter"]).fit(X["entrenamiento"], y["entrenamiento"])
                mv = evaluar(y["validacion"], clf.predict_proba(X["validacion"]), clases)
                if mejor is None or mv["f1_macro"] > mejor[0]:
                    mejor = (mv["f1_macro"], C, clf)
            _, C, clf = mejor
            r = {"base": base, "lado": lado, "dim": int(X["entrenamiento"].shape[1]), "C": C}
            for p in X:
                m_ = evaluar(y[p], clf.predict_proba(X[p]), clases)
                r[f"{p}_exactitud"], r[f"{p}_f1"] = round(m_["exactitud"], 4), round(m_["f1_macro"], 4)
            filas.append(r)
            print("  " + json.dumps(r), flush=True)
    carpeta = RAIZ / cfg["rutas"]["resultados"]
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "diagnostico_logistica.json").write_text(json.dumps(filas, indent=2), encoding="utf-8")


def main():
    ap = argumentos(__doc__)
    ap.add_argument("--paso", required=True, choices=["lote", "pesos", "logistica"])
    ap.add_argument("--bases", nargs="+", default=["mobilenet_v3_large", "resnet18", "efficientnet_b0"])
    ap.add_argument("--lados", nargs="+", type=int, default=[160, 224])
    ap.add_argument("--C", nargs="+", type=float, default=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0])
    args = ap.parse_args()
    cfg, cfg_datos = cargar_configs(args)
    fijar_semilla(cfg["comun"]["semilla"], cfg["comun"]["determinista"])
    torch.set_num_threads(cfg["comun"]["hilos"])
    if args.paso == "lote":
        paso_lote(cfg, cfg_datos, cfg["transfer"]["lado"])
    elif args.paso == "pesos":
        paso_pesos(cfg, cfg_datos)
    else:
        paso_logistica(cfg, cfg_datos, args.bases, args.lados, args.C)


if __name__ == "__main__":
    main()
