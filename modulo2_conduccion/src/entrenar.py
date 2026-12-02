"""Entrena y evalúa los modelos del Módulo 2: --modelo {logistica, cnn_cero, transfer}.

- logistica: regresión logística multinomial (sklearn, C elegido en validación) sobre características de la base
  preentrenada congelada de `transfer.base`, extraídas una vez y sin aumento de datos (modelo de referencia).
- cnn_cero: CNN diseñada por nosotros. transfer: red liviana preentrenada con ajuste fino.
Guarda el modelo en models/, y en resultados/modelos/<nombre>/ la config, la historia por época, las métricas,
las matrices de confusión y las probabilidades por imagen.
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ
from datos_imagenes import AumentoLote, Normalizar, argumentos, cargar_configs, cargar_particiones
from metricas import evaluar, guardar_resultados, resumen_texto
from modelos import ModeloTransfer, construir, fijar_cache_pesos

sys.path.insert(0, str(RAIZ))
from common.reproducibilidad import Cronometro, contar_parametros, fijar_semilla  # noqa: E402


# ------------------------------------------------------------------------------------ utilidades
def dispositivo(cfg):
    """cpu (por defecto, reproducible) o mps/cuda si se pide en comun.dispositivo y está disponible."""
    d = str(cfg["comun"].get("dispositivo", "cpu"))
    if d == "mps" and not torch.backends.mps.is_available():
        d = "cpu"
    if d == "cuda" and not torch.cuda.is_available():
        d = "cpu"
    return torch.device(d)


@torch.no_grad()
def predecir(modelo, ds, norm, batch):
    """Probabilidades (softmax) y pérdida media de entropía cruzada sobre un dataset, en modo eval."""
    modelo.eval()
    dev = next(modelo.parameters()).device
    salidas, perdida = [], 0.0
    for i in range(0, len(ds), batch):
        lg = modelo(norm(ds.x[i:i + batch]).to(dev)).cpu()
        perdida += nn.functional.cross_entropy(lg, ds.y[i:i + batch], reduction="sum").item()
        salidas.append(torch.softmax(lg, 1))
    return torch.cat(salidas).numpy(), perdida / len(ds)


@torch.no_grad()
def extraer(modelo, ds, norm, batch):
    modelo.eval()
    return torch.cat([modelo.caracteristicas(norm(ds.x[i:i + batch])) for i in range(0, len(ds), batch)]).numpy()


def factor_lr(epoca, total, calentamiento):
    if epoca < calentamiento:
        return (epoca + 1) / (calentamiento + 1)
    return 0.5 * (1 + math.cos(math.pi * (epoca - calentamiento) / max(1, total - calentamiento)))


class Registro:
    """Imprime y escribe en resultados/modelos/<nombre>/log.txt (una línea por evento, con flush) para seguir el avance."""

    def __init__(self, carpeta):
        carpeta.mkdir(parents=True, exist_ok=True)
        self.f = open(carpeta / "log.txt", "w", encoding="utf-8")

    def __call__(self, msg):
        linea = f"{time.strftime('%H:%M:%S')} {msg}"
        print(linea, flush=True)
        self.f.write(linea + chr(10))
        self.f.flush()


def carpeta_resultados(cfg, nombre):
    return RAIZ / cfg["rutas"]["resultados"] / nombre


def guardar_config(carpeta, cfg, extra):
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "config.yaml").write_text(yaml.safe_dump({"config": cfg, **extra}, allow_unicode=True, sort_keys=False), encoding="utf-8")


# ------------------------------------------------------------------------------------ logística (referencia)
def entrenar_logistica(cfg, cfg_datos, nombre):
    lg = cfg["logistica"]
    crono = Cronometro()
    log = Registro(carpeta_resultados(cfg, nombre))
    log(f"inicio logística sobre base {cfg['transfer']['base']} a {lg['lado']} px")
    fijar_cache_pesos(cfg)
    datos = cargar_particiones(cfg, cfg_datos, lg["lado"])
    clases = datos["entrenamiento"].clases
    norm = Normalizar(cfg["entrada"]["media"], cfg["entrada"]["desviacion"])
    base = ModeloTransfer(cfg["transfer"]["base"], len(clases), 0, 0.0)   # base totalmente congelada
    carac = {}
    with crono("extraccion_caracteristicas"):
        for p, ds in datos.items():
            carac[p] = extraer(base, ds, norm, lg["tam_lote"])
            log(f"características {p}: {carac[p].shape}")
    esc = StandardScaler().fit(carac["entrenamiento"])
    X = {p: esc.transform(v) for p, v in carac.items()}
    y = {p: ds.y.numpy() for p, ds in datos.items()}
    busqueda, mejor = [], None
    with crono("ajuste_logistica"):
        for C in lg["C"]:
            clf = LogisticRegression(C=C, max_iter=lg["max_iter"], class_weight="balanced" if lg["pesos_clase"] else None)
            clf.fit(X["entrenamiento"], y["entrenamiento"])
            m = evaluar(y["validacion"], clf.predict_proba(X["validacion"]), clases)
            busqueda.append({"C": C, "val_f1_macro": m["f1_macro"], "val_exactitud": m["exactitud"]})
            log(f"C={C}: F1 macro val {m['f1_macro']:.4f}, exactitud {m['exactitud']:.4f}")
            if mejor is None or m["f1_macro"] > mejor[0]:
                mejor = (m["f1_macro"], C, clf)
    _, C, clf = mejor
    probas = {p: clf.predict_proba(X[p]) for p in ("entrenamiento", "validacion", "prueba")}
    metricas = {p: evaluar(y[p], probas[p], clases) for p in probas}
    metricas.update({"C_elegido": C, "busqueda_C": busqueda, "base": cfg["transfer"]["base"], "lado": lg["lado"],
                     "tiempos_s": crono.tiempos, "dimension_caracteristicas": int(X["entrenamiento"].shape[1])})
    guardar_resultados(carpeta_resultados(cfg, nombre), metricas, probas, {p: ds.df for p, ds in datos.items()}, clases)
    guardar_config(carpeta_resultados(cfg, nombre), cfg, {"modelo": "logistica"})
    d = RAIZ / cfg["rutas"]["modelos"]
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": esc, "clf": clf, "base": cfg["transfer"]["base"], "lado": lg["lado"], "clases": clases}, d / f"m2_{nombre}.joblib")
    return metricas


# ------------------------------------------------------------------------------------ redes (cnn_cero, transfer)
def entrenar_red(cfg, cfg_datos, modelo_nombre, nombre, max_por_particion=None, preentrenado=True, datos=None, guardar_modelo=True):
    en = cfg["entrenamiento"]
    lado = cfg[modelo_nombre]["lado"]
    crono = Cronometro()
    log = Registro(carpeta_resultados(cfg, nombre))
    log(f"inicio {modelo_nombre} '{nombre}': hilos torch={cfg['comun']['hilos']}, épocas máx.={en['epocas']}, lado={lado}")
    with crono("carga_datos"):
        if datos is None:
            datos = cargar_particiones(cfg, cfg_datos, lado, max_por_particion=max_por_particion, semilla=cfg["comun"]["semilla"])
    clases = datos["entrenamiento"].clases
    tr, va, te = datos["entrenamiento"], datos["validacion"], datos["prueba"]
    dev = dispositivo(cfg)
    modelo = construir(cfg, modelo_nombre, len(clases), preentrenado=preentrenado).to(dev)
    log(f"dispositivo: {dev}")
    n_entrenables = contar_parametros(modelo)
    n_total = int(sum(p.numel() for p in modelo.parameters()))
    log(f"parámetros entrenables: {n_entrenables:,} de {n_total:,}")

    if modelo_nombre == "transfer":
        t = cfg["transfer"]
        grupos = modelo.grupos_parametros(t["lr_base"], t["lr_cabeza"], en["weight_decay"])
    else:
        grupos = [{"params": [p for p in modelo.parameters() if p.requires_grad], "lr": cfg["cnn_cero"]["lr"], "weight_decay": en["weight_decay"]}]
    if en["optimizador"] == "adamw":
        opt = torch.optim.AdamW(grupos)
    elif en["optimizador"] == "sgd":
        opt = torch.optim.SGD(grupos, momentum=en["momentum"], nesterov=True)
    else:
        raise ValueError(en["optimizador"])
    if en["scheduler"] == "coseno":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: factor_lr(e, en["epocas"], en["calentamiento_epocas"]))
    elif en["scheduler"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=en["plateau_factor"], patience=en["plateau_paciencia"])
    else:
        sched = None

    pesos = None
    if en["pesos_clase"]:
        cnt = torch.bincount(tr.y, minlength=len(clases)).float()
        pesos = cnt.sum() / (len(clases) * cnt)
    criterio = nn.CrossEntropyLoss(weight=None if pesos is None else pesos.to(dev), label_smoothing=en["suavizado_etiquetas"])
    norm = Normalizar(cfg["entrada"]["media"], cfg["entrada"]["desviacion"])
    aug = AumentoLote(cfg) if cfg["aumento"]["activo"] else None
    gen = torch.Generator().manual_seed(cfg["comun"]["semilla"])

    historia, mejor_f1, mejor_estado, mejor_epoca, sin_mejora = [], -1.0, None, -1, 0
    with crono("entrenamiento"):
        for ep in range(en["epocas"]):
            t0 = time.perf_counter()
            modelo.train()
            perm = torch.randperm(len(tr), generator=gen)
            perdida, aciertos, vistos = 0.0, 0, 0
            for i in range(0, len(tr), en["batch"]):
                ix = perm[i:i + en["batch"]]
                if len(ix) < 2:
                    continue    # BatchNorm no admite lotes de 1
                x = tr.x[ix]
                x = (aug(x) if aug is not None else norm(x)).to(dev)   # el aumento se calcula en CPU y el lote pasa al dispositivo
                y = tr.y[ix].to(dev)
                lg = modelo(x)
                loss = criterio(lg, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if en["recorte_gradiente"] > 0:
                    nn.utils.clip_grad_norm_(modelo.parameters(), en["recorte_gradiente"])
                opt.step()
                perdida += loss.item() * len(ix)
                aciertos += (lg.argmax(1) == y).sum().item()
                vistos += len(ix)
            t_train = time.perf_counter() - t0
            pv, lv = predecir(modelo, va, norm, en["batch"])
            mv = evaluar(va.y.numpy(), pv, clases)
            lr_actual = [g["lr"] for g in opt.param_groups]
            if sched is not None:
                sched.step(mv["f1_macro"]) if en["scheduler"] == "plateau" else sched.step()
            h = {"epoca": ep + 1, "train_loss": perdida / vistos, "train_exactitud": aciertos / vistos, "val_loss": lv,
                 "val_exactitud": mv["exactitud"], "val_f1_macro": mv["f1_macro"], "lr": lr_actual,
                 "tiempo_train_s": round(t_train, 1), "tiempo_epoca_s": round(time.perf_counter() - t0, 1)}
            historia.append(h)
            log(f"época {ep + 1}/{en['epocas']}: loss {h['train_loss']:.4f} acc {h['train_exactitud']:.3f} | val loss {lv:.4f} "
                  f"acc {mv['exactitud']:.3f} F1 {mv['f1_macro']:.4f} | {h['tiempo_epoca_s']:.0f}s")
            if mv["f1_macro"] > mejor_f1:
                mejor_f1, mejor_epoca, sin_mejora = mv["f1_macro"], ep + 1, 0
                mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            else:
                sin_mejora += 1
                if sin_mejora >= en["paciencia"]:
                    log(f"parada temprana (sin mejora en {en['paciencia']} épocas)")
                    break
    modelo.load_state_dict(mejor_estado)
    with crono("evaluacion"):
        probas = {p: predecir(modelo, ds, norm, en["batch"])[0] for p, ds in datos.items()}
    metricas = {p: evaluar(datos[p].y.numpy(), probas[p], clases) for p in probas}
    n_ep = len(historia)
    metricas.update({"mejor_epoca": mejor_epoca, "epocas_corridas": n_ep, "parametros_entrenables": n_entrenables, "parametros_totales": n_total,
                     "tiempos_s": crono.tiempos, "tiempo_medio_epoca_s": crono.tiempos["entrenamiento"] / n_ep, "lado": lado})
    carpeta = carpeta_resultados(cfg, nombre)
    guardar_resultados(carpeta, metricas, probas, {p: ds.df for p, ds in datos.items()}, clases)
    guardar_config(carpeta, cfg, {"modelo": modelo_nombre, "semilla": cfg["comun"]["semilla"], "parametros_entrenables": n_entrenables})
    (carpeta / "historia.json").write_text(json.dumps(historia, indent=2), encoding="utf-8")
    d = RAIZ / cfg["rutas"]["modelos"]
    d.mkdir(parents=True, exist_ok=True)
    if guardar_modelo:
        torch.save({"modelo": modelo_nombre, "config": cfg, "state_dict": {k: v.cpu() for k, v in modelo.state_dict().items()},
                    "clases": clases, "lado": lado, "mejor_epoca": mejor_epoca}, d / f"m2_{nombre}.pt")
    metricas["historia"] = historia
    return metricas


def main():
    ap = argumentos(__doc__)
    ap.add_argument("--modelo", required=True, choices=["logistica", "cnn_cero", "transfer"])
    ap.add_argument("--nombre", default=None, help="nombre de la corrida (defecto: el del modelo)")
    args = ap.parse_args()
    cfg, cfg_datos = cargar_configs(args)
    nombre = args.nombre or args.modelo
    fijar_semilla(cfg["comun"]["semilla"], cfg["comun"]["determinista"])
    torch.set_num_threads(cfg["comun"]["hilos"])
    t0 = time.perf_counter()
    print(f"[entrenar] modelo={args.modelo} nombre={nombre} semilla={cfg['comun']['semilla']}", flush=True)
    m = entrenar_logistica(cfg, cfg_datos, nombre) if args.modelo == "logistica" else entrenar_red(cfg, cfg_datos, args.modelo, nombre)
    for p in ("validacion", "prueba"):
        print("[entrenar] " + resumen_texto(p, m[p]))
    print(f"[entrenar] tiempos (s): { {k: round(v, 1) for k, v in m['tiempos_s'].items()} }; total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
