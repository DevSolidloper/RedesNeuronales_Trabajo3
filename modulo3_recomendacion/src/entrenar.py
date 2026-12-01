"""Entrenamiento de modelos del Módulo 3 con muestreo de negativos y parada temprana."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from common.configuracion import agregar_argumentos, cargar_con_sets
from common.reproducibilidad import Cronometro, contar_parametros, fijar_semilla
from modulo3_recomendacion.src.comun import asegurar_directorios, cargar_json, guardar_json
from modulo3_recomendacion.src.metricas import evaluar_ranking
from modulo3_recomendacion.src.modelos import (
    ModeloColaborativoSVD,
    ModeloPopularidad,
    RecomendadorNeuronalHibrido,
)


def cargar_dataset_procesado(cfg_datos):
    proc_dir = Path(cfg_datos["rutas"]["processed_dir"])
    inter = pd.read_csv(proc_dir / "m3_interacciones.csv")
    destinos = pd.read_csv(proc_dir / "m3_destinos.csv")
    usuarios = pd.read_csv(proc_dir / "m3_usuarios.csv")
    X_user = np.load(proc_dir / "m3_X_user.npy")
    X_dest = np.load(proc_dir / "m3_X_dest.npy")
    meta = cargar_json(proc_dir / "m3_meta.json")
    return inter, destinos, usuarios, X_user, X_dest, meta


def construir_diccionarios_split(inter):
    vistos_train = {}
    rel_val = {}
    rel_test = {}
    for row in inter.itertuples(index=False):
        u = int(row.user_idx)
        d = int(row.dest_idx)
        if row.split == "train":
            vistos_train.setdefault(u, set()).add(d)
        elif row.split == "val" and int(row.Relevante) == 1:
            rel_val.setdefault(u, set()).add(d)
        elif row.split == "test" and int(row.Relevante) == 1:
            rel_test.setdefault(u, set()).add(d)
    return vistos_train, rel_val, rel_test


def generar_lotes_entrenamiento(train_pos, vistos_train, n_items, n_negativos, rng):
    u_pos = train_pos["user_idx"].to_numpy(dtype=np.int64)
    d_pos = train_pos["dest_idx"].to_numpy(dtype=np.int64)

    n_p = len(u_pos)
    u_all = np.repeat(u_pos, 1 + n_negativos)
    d_all = np.empty(n_p * (1 + n_negativos), dtype=np.int64)
    y_all = np.zeros(n_p * (1 + n_negativos), dtype=np.float32)

    stride = 1 + n_negativos
    d_all[0::stride] = d_pos
    y_all[0::stride] = 1.0

    for i, u in enumerate(u_pos):
        prohibidos = vistos_train.get(int(u), set())
        neg_elegidos = []
        intentos = 0
        while len(neg_elegidos) < n_negativos and intentos < n_negativos * 20:
            cand = int(rng.integers(0, n_items))
            if cand not in prohibidos:
                neg_elegidos.append(cand)
            intentos += 1
        while len(neg_elegidos) < n_negativos:
            neg_elegidos.append(int(rng.integers(0, n_items)))
        d_all[i * stride + 1 : (i + 1) * stride] = neg_elegidos

    perm = rng.permutation(len(u_all))
    return u_all[perm], d_all[perm], y_all[perm]


def entrenar_red_neuronal(
    inter,
    X_user,
    X_dest,
    meta,
    cfg_red,
    semilla=42,
    ks=(5, 10, 15, 20),
    k_principal=10,
):
    fijar_semilla(semilla, determinista=True)
    rng = np.random.default_rng(semilla)
    crono = Cronometro()

    n_u = meta["n_usuarios"]
    n_d = meta["n_destinos"]
    vistos_train, rel_val, rel_test = construir_diccionarios_split(inter)
    train_pos = inter[(inter["split"] == "train") & (inter["Relevante"] == 1)].copy()

    modelo = RecomendadorNeuronalHibrido(
        n_usuarios=n_u,
        n_items=n_d,
        dim_user_feat=X_user.shape[1],
        dim_dest_feat=X_dest.shape[1],
        dim_embedding=cfg_red["dim_embedding"],
        capas_ocultas=cfg_red["capas_ocultas"],
        dropout=cfg_red["dropout"],
        usar_contenido_usuario=cfg_red["usar_contenido_usuario"],
        usar_contenido_destino=cfg_red["usar_contenido_destino"],
    )
    n_params = contar_parametros(modelo)

    X_user_t = torch.tensor(X_user, dtype=torch.float32)
    X_dest_t = torch.tensor(X_dest, dtype=torch.float32)

    optimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=float(cfg_red["lr"]),
        weight_decay=float(cfg_red["weight_decay"]),
    )
    criterio = nn.BCEWithLogitsLoss()

    mejor_ndcg = -1.0
    mejor_epoca = 0
    mejor_estado = None
    sin_mejora = 0
    historial_curvas = []
    batch_size = int(cfg_red["batch_size"])

    with crono("entrenamiento"):
        for epoca in range(1, int(cfg_red["epocas_max"]) + 1):
            modelo.train()
            u_all, d_all, y_all = generar_lotes_entrenamiento(
                train_pos, vistos_train, n_d, int(cfg_red["negativos_por_positivo"]), rng
            )
            perdida_acum = 0.0
            n_muestras = len(u_all)

            for ini in range(0, n_muestras, batch_size):
                fin = min(ini + batch_size, n_muestras)
                ub = torch.tensor(u_all[ini:fin], dtype=torch.long)
                db = torch.tensor(d_all[ini:fin], dtype=torch.long)
                yb = torch.tensor(y_all[ini:fin], dtype=torch.float32)

                optimizador.zero_grad()
                logits = modelo(ub, db, X_user_t[ub], X_dest_t[db])
                loss = criterio(logits, yb)
                loss.backward()
                optimizador.step()
                perdida_acum += float(loss.item()) * (fin - ini)

            loss_train = perdida_acum / max(1, n_muestras)

            # Evaluación en validación
            scores_val = modelo.predecir_matriz_completa(X_user_t, X_dest_t)
            metricas_val = evaluar_ranking(scores_val, vistos_train, rel_val, ks=(k_principal,))
            ndcg_val = metricas_val[f"@{k_principal}"]["ndcg"]

            # Pérdida proxy de validación (positivos de val vs muestras aleatorias)
            val_pos = inter[(inter["split"] == "val") & (inter["Relevante"] == 1)]
            if len(val_pos) > 0:
                with torch.no_grad():
                    uv = torch.tensor(val_pos["user_idx"].to_numpy(), dtype=torch.long)
                    dv = torch.tensor(val_pos["dest_idx"].to_numpy(), dtype=torch.long)
                    dn = torch.tensor(rng.integers(0, n_d, size=len(uv)), dtype=torch.long)
                    lv_pos = criterio(modelo(uv, dv, X_user_t[uv], X_dest_t[dv]), torch.ones(len(uv)))
                    lv_neg = criterio(modelo(uv, dn, X_user_t[uv], X_dest_t[dn]), torch.zeros(len(uv)))
                    loss_val = float(0.5 * (lv_pos.item() + lv_neg.item()))
            else:
                loss_val = loss_train

            historial_curvas.append({
                "epoca": epoca,
                "loss_train": loss_train,
                "loss_val": loss_val,
                f"ndcg_val@{k_principal}": ndcg_val,
            })

            if ndcg_val > mejor_ndcg:
                mejor_ndcg = ndcg_val
                mejor_epoca = epoca
                mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
                sin_mejora = 0
            else:
                sin_mejora += 1
                if sin_mejora >= int(cfg_red["paciencia"]):
                    break

    if mejor_estado is not None:
        modelo.load_state_dict(mejor_estado)

    scores_final = modelo.predecir_matriz_completa(X_user_t, X_dest_t)
    metricas_val_final = evaluar_ranking(scores_final, vistos_train, rel_val, ks=ks)
    metricas_test_final = evaluar_ranking(scores_final, vistos_train, rel_test, ks=ks)

    info = {
        "semilla": int(semilla),
        "n_parametros": n_params,
        "mejor_epoca": int(mejor_epoca),
        "epocas_ejecutadas": len(historial_curvas),
        "tiempo_segundos": round(crono.tiempos["entrenamiento"], 4),
        "metricas_val": metricas_val_final,
        "metricas_test": metricas_test_final,
        "curvas": historial_curvas,
    }
    return modelo, scores_final, info


def main():
    parser = argparse.ArgumentParser(description="Entrena referencias y red neuronal del Módulo 3.")
    agregar_argumentos(parser, "modulo3_recomendacion/configs/modelos.yaml")
    parser.add_argument("--datos-config", default="modulo3_recomendacion/configs/datos.yaml")
    args = parser.parse_args()

    cfg_mod = cargar_con_sets(args.config, args.sets)
    cfg_dat = cargar_con_sets(args.datos_config, [])
    asegurar_directorios(cfg_dat)

    inter, destinos, usuarios, X_user, X_dest, meta = cargar_dataset_procesado(cfg_dat)
    vistos_train, rel_val, rel_test = construir_diccionarios_split(inter)
    train_df = inter[inter["split"] == "train"].copy()
    ks = tuple(cfg_dat["evaluacion"]["ks"])
    k_p = int(cfg_dat["evaluacion"]["k_principal"])
    models_dir = Path(cfg_dat["rutas"]["models_dir"])

    # 1. Popularidad
    crono = Cronometro()
    with crono("pop"):
        mod_pop = ModeloPopularidad(
            peso_conteo=cfg_mod["referencias"]["popularidad"]["peso_conteo"],
            peso_catalogo=cfg_mod["referencias"]["popularidad"]["peso_popularity_catalogo"],
        ).ajustar(train_df, meta["n_usuarios"], meta["n_destinos"], destinos["Popularity"].to_numpy())
        scores_pop = mod_pop.predecir_matriz()
    np.save(models_dir / "popularidad_scores.npy", mod_pop.scores_items)
    guardar_json({
        "modelo": "Popularidad",
        "n_parametros": int(meta["n_destinos"]),
        "tiempo_segundos": round(crono.tiempos["pop"], 4),
        "metricas_val": evaluar_ranking(scores_pop, vistos_train, rel_val, ks=ks),
        "metricas_test": evaluar_ranking(scores_pop, vistos_train, rel_test, ks=ks),
    }, models_dir / "popularidad_meta.json")

    # 2. Filtrado colaborativo SVD
    with crono("svd"):
        mod_svd = ModeloColaborativoSVD(
            n_componentes=cfg_mod["referencias"]["colaborativo_svd"]["n_componentes"]
        ).ajustar(train_df, meta["n_usuarios"], meta["n_destinos"])
        scores_svd = mod_svd.predecir_matriz()
    np.save(models_dir / "svd_predicciones.npy", scores_svd)
    n_comp = cfg_mod["referencias"]["colaborativo_svd"]["n_componentes"]
    guardar_json({
        "modelo": "Colaborativo_SVD",
        "n_parametros": int((meta["n_usuarios"] + meta["n_destinos"] + 1) * n_comp),
        "tiempo_segundos": round(crono.tiempos["svd"], 4),
        "metricas_val": evaluar_ranking(scores_svd, vistos_train, rel_val, ks=ks),
        "metricas_test": evaluar_ranking(scores_svd, vistos_train, rel_test, ks=ks),
    }, models_dir / "svd_meta.json")

    # 3. Red Neuronal Híbrida (corrida base)
    modelo_nn, scores_nn, info_nn = entrenar_red_neuronal(
        inter, X_user, X_dest, meta, cfg_mod["red_neuronal"],
        semilla=cfg_mod["semilla_base"], ks=ks, k_principal=k_p
    )
    torch.save(modelo_nn.state_dict(), models_dir / "red_hibrida_base.pt")
    guardar_json({**info_nn, "config_red": cfg_mod["red_neuronal"]}, models_dir / "red_hibrida_base.json")
    print(
        f"Base entrenada | Pop NDCG@{k_p}={evaluar_ranking(scores_pop, vistos_train, rel_test, ks=(k_p,))[f'@{k_p}']['ndcg']:.4f} | "
        f"SVD NDCG@{k_p}={evaluar_ranking(scores_svd, vistos_train, rel_test, ks=(k_p,))[f'@{k_p}']['ndcg']:.4f} | "
        f"Red Neuronal NDCG@{k_p}={info_nn['metricas_test'][f'@{k_p}']['ndcg']:.4f}"
    )


if __name__ == "__main__":
    main()