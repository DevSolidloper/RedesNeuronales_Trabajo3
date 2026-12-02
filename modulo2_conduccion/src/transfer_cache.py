"""Ajuste fino con activaciones en caché: los bloques de la base que nunca se descongelan se evalúan una sola vez por imagen
y solo se entrenan los bloques finales y la cabeza sobre esas activaciones.

Como los bloques congelados están en modo eval, el resultado en inferencia es idéntico al del modelo completo (ModeloTransfer),
que es el que se guarda. La contrapartida es que no hay aumento de datos sobre la imagen durante el ajuste fino.
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ
from datos_imagenes import Normalizar
from entrenar import Registro, carpeta_resultados, dispositivo, factor_lr, guardar_config
from metricas import evaluar, guardar_resultados
from modelos import ModeloTransfer, fijar_cache_pesos

sys.path.insert(0, str(RAIZ))
from common.reproducibilidad import Cronometro, contar_parametros  # noqa: E402


@torch.no_grad()
def preparar_cache(cfg, datos):
    """Activaciones de los bloques congelados (todos menos los últimos transfer.cache_bloques_cola) para cada partición."""
    t, dev = cfg["transfer"], dispositivo(cfg)
    fijar_cache_pesos(cfg)
    base = ModeloTransfer(t["base"], 5, 0, 0.0).to(dev).eval()
    corte = len(base.bloques) - int(t["cache_bloques_cola"])
    norm = Normalizar(cfg["entrada"]["media"], cfg["entrada"]["desviacion"])
    A = {}
    for p, ds in datos.items():
        trozos = []
        for i in range(0, len(ds), 64):
            x = norm(ds.x[i:i + 64]).to(dev)
            for b in base.bloques[:corte]:
                x = b(x)
            trozos.append(x)
        A[p] = torch.cat(trozos)
    return {"corte": corte, "A": A, "y": {p: ds.y.to(dev) for p, ds in datos.items()}, "df": {p: ds.df for p, ds in datos.items()},
            "clases": datos["entrenamiento"].clases}


def _logits(modelo, a, corte):
    for b in modelo.bloques[corte:]:
        a = b(a)
    return modelo.cabeza(modelo.pool(a).flatten(1))


@torch.no_grad()
def _predecir(modelo, A, corte):
    modelo.eval()
    return torch.cat([torch.softmax(_logits(modelo, A[i:i + 256], corte), 1) for i in range(0, len(A), 256)]).cpu().numpy()


def entrenar_transfer_cache(cfg, cfg_datos, nombre, cache, guardar_modelo=True):
    """Misma interfaz de resultados que entrenar.entrenar_red (métricas, probabilidades, historia y modelo completo guardado)."""
    en, t, dev = cfg["entrenamiento"], cfg["transfer"], dispositivo(cfg)
    clases, corte, A, y = cache["clases"], cache["corte"], cache["A"], cache["y"]
    k = int(t["bloques_descongelados"])
    if k > int(t["cache_bloques_cola"]):
        raise ValueError("transfer.bloques_descongelados no puede superar transfer.cache_bloques_cola")
    crono, log = Cronometro(), Registro(carpeta_resultados(cfg, nombre))
    fijar_cache_pesos(cfg)
    modelo = ModeloTransfer(t["base"], len(clases), k, t["dropout"]).to(dev)
    n_ent, n_tot = contar_parametros(modelo), int(sum(p.numel() for p in modelo.parameters()))
    log(f"inicio transfer (caché) '{nombre}': base {t['base']}, {k} bloques descongelados, {n_ent:,} parámetros entrenables de {n_tot:,}, {dev}")
    opt = torch.optim.AdamW(modelo.grupos_parametros(t["lr_base"], t["lr_cabeza"], en["weight_decay"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: factor_lr(e, en["epocas"], en["calentamiento_epocas"]))
    criterio = nn.CrossEntropyLoss(label_smoothing=en["suavizado_etiquetas"])
    gen = torch.Generator().manual_seed(cfg["comun"]["semilla"])
    n = len(A["entrenamiento"])
    historia, mejor_f1, mejor_estado, mejor_epoca, sin_mejora = [], -1.0, None, -1, 0
    with crono("entrenamiento"):
        for ep in range(en["epocas"]):
            t0 = time.perf_counter()
            modelo.train()
            perm = torch.randperm(n, generator=gen).to(dev)
            perdida, aciertos, vistos = 0.0, 0, 0
            for i in range(0, n, en["batch"]):
                ix = perm[i:i + en["batch"]]
                if len(ix) < 2:
                    continue
                lg = _logits(modelo, A["entrenamiento"][ix], corte)
                loss = criterio(lg, y["entrenamiento"][ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                perdida += loss.item() * len(ix)
                aciertos += (lg.argmax(1) == y["entrenamiento"][ix]).sum().item()
                vistos += len(ix)
            pv = _predecir(modelo, A["validacion"], corte)
            mv = evaluar(y["validacion"].cpu().numpy(), pv, clases)
            with torch.no_grad():
                lv = float(-(torch.log(torch.tensor(pv).clamp_min(1e-12))[range(len(pv)), y["validacion"].cpu()]).mean())
            sched.step()
            h = {"epoca": ep + 1, "train_loss": perdida / vistos, "train_exactitud": aciertos / vistos, "val_loss": lv,
                 "val_exactitud": mv["exactitud"], "val_f1_macro": mv["f1_macro"], "tiempo_epoca_s": round(time.perf_counter() - t0, 1)}
            historia.append(h)
            if mv["f1_macro"] > mejor_f1:
                mejor_f1, mejor_epoca, sin_mejora = mv["f1_macro"], ep + 1, 0
                mejor_estado = {kk: v.detach().cpu().clone() for kk, v in modelo.state_dict().items()}
            else:
                sin_mejora += 1
                if sin_mejora >= en["paciencia"]:
                    break
    log(f"mejor época {mejor_epoca} de {len(historia)}: F1 macro de validación {mejor_f1:.4f}")
    modelo.load_state_dict(mejor_estado)
    with crono("evaluacion"):
        probas = {p: _predecir(modelo, A[p], corte) for p in A}
    metricas = {p: evaluar(y[p].cpu().numpy(), probas[p], clases) for p in probas}
    metricas.update({"mejor_epoca": mejor_epoca, "epocas_corridas": len(historia), "parametros_entrenables": n_ent, "parametros_totales": n_tot,
                     "tiempos_s": crono.tiempos, "tiempo_medio_epoca_s": crono.tiempos["entrenamiento"] / len(historia), "lado": t["lado"]})
    carpeta = carpeta_resultados(cfg, nombre)
    guardar_resultados(carpeta, metricas, probas, cache["df"], clases)
    guardar_config(carpeta, cfg, {"modelo": "transfer", "semilla": cfg["comun"]["semilla"], "parametros_entrenables": n_ent})
    (carpeta / "historia.json").write_text(json.dumps(historia, indent=2), encoding="utf-8")
    if guardar_modelo:
        d = RAIZ / cfg["rutas"]["modelos"]
        torch.save({"modelo": "transfer", "config": cfg, "state_dict": {kk: v.cpu() for kk, v in modelo.state_dict().items()},
                    "clases": clases, "lado": t["lado"], "mejor_epoca": mejor_epoca}, d / f"m2_{nombre}.pt")
    metricas["historia"] = historia
    return metricas
