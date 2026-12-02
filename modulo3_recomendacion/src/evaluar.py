"""Evaluación integral, análisis de negocio y generación de figuras del Módulo 3."""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from common.configuracion import agregar_argumentos, cargar_con_sets
from modulo3_recomendacion.src.comun import (
    asegurar_directorios,
    cargar_json,
    configurar_estilo_graficas,
    guardar_json,
)
from modulo3_recomendacion.src.entrenar import cargar_dataset_procesado, construir_diccionarios_split
from modulo3_recomendacion.src.metricas import evaluar_ranking
from modulo3_recomendacion.src.modelos import RecomendadorNeuronalHibrido


def cargar_modelo_final(models_dir, meta):
    info_final = cargar_json(models_dir / "red_hibrida_final.json")
    if "curvas" not in info_final:
        if "historial" in info_final:
            info_final["curvas"] = info_final["historial"]
        elif (models_dir / "red_hibrida_base.json").exists():
            info_base = cargar_json(models_dir / "red_hibrida_base.json")
            info_final["curvas"] = info_base.get("curvas", info_base.get("historial", []))
    cfg_red = info_final["config_red"]
    modelo = RecomendadorNeuronalHibrido(
        n_usuarios=meta["n_usuarios"],
        n_items=meta["n_destinos"],
        dim_user_feat=meta["dim_user_feat"],
        dim_dest_feat=meta["dim_dest_feat"],
        dim_embedding=cfg_red["dim_embedding"],
        capas_ocultas=cfg_red["capas_ocultas"],
        dropout=cfg_red["dropout"],
        usar_contenido_usuario=cfg_red["usar_contenido_usuario"],
        usar_contenido_destino=cfg_red["usar_contenido_destino"],
    )
    modelo.load_state_dict(torch.load(models_dir / "red_hibrida_final.pt", map_location="cpu"))
    modelo.eval()
    return modelo, info_final


def generar_todas_figuras(
    figures_dir,
    meta,
    info_final,
    met_pop,
    met_svd,
    met_nn,
    df_semillas,
    destinos,
    emb_destinos,
    ks,
    k_p,
):
    configurar_estilo_graficas()
    fig_dir = Path(figures_dir)

    # 1. Curvas de aprendizaje con parada temprana
    curvas = pd.DataFrame(info_final["curvas"])
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    ax1.plot(curvas["epoca"], curvas["loss_train"], label="Pérdida BCE entrenamiento", color="#1f77b4")
    ax1.plot(curvas["epoca"], curvas["loss_val"], label="Pérdida BCE validación", color="#ff7f0e")
    ep_best = info_final["curvas"][int(np.argmax(curvas[f"ndcg_val@{k_p}"]))]["epoca"]
    ax1.axvline(ep_best, color="#d62728", linestyle="--", label=f"Parada temprana (época {ep_best})")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Pérdida BCE")
    ax1.set_title("Curvas de aprendizaje — Red Neuronal Híbrida")
    ax1.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "m3_curvas_aprendizaje.png")
    plt.close(fig)

    # 2. Precision, Recall y NDCG en función de K
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, metrica, titulo in zip(
        axes, ["precision", "recall", "ndcg"], ["Precision@K", "Recall@K", "NDCG@K"]
    ):
        ax.plot(ks, [met_pop[f"@{k}"][metrica] for k in ks], marker="s", label="Popularidad")
        ax.plot(ks, [met_svd[f"@{k}"][metrica] for k in ks], marker="^", label="Colaborativo SVD")
        ax.plot(ks, [met_nn[f"@{k}"][metrica] for k in ks], marker="o", linewidth=2, label="Red Neuronal Híbrida")
        ax.set_title(titulo)
        ax.set_xlabel("K (destinos recomendados)")
        ax.set_ylabel(titulo)
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "m3_metricas_por_k.png")
    plt.close(fig)

    # 3. Cobertura del catálogo y concentración (Gini) por K
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, metrica, titulo in zip(
        axes,
        ["cobertura", "gini_concentracion"],
        ["Cobertura del catálogo vs. K", "Concentración de recomendaciones (Índice Gini)"],
    ):
        ax.plot(ks, [met_pop[f"@{k}"][metrica] for k in ks], marker="s", label="Popularidad")
        ax.plot(ks, [met_svd[f"@{k}"][metrica] for k in ks], marker="^", label="Colaborativo SVD")
        ax.plot(ks, [met_nn[f"@{k}"][metrica] for k in ks], marker="o", linewidth=2, label="Red Neuronal Híbrida")
        ax.set_title(titulo)
        ax.set_xlabel("K")
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "m3_cobertura_concentracion.png")
    plt.close(fig)

    # 4. Comparación entre modelos (boxplot de 30 semillas vs referencias)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.boxplot(
        [df_semillas[f"ndcg_test@{k_p}"].to_numpy()],
        tick_labels=["Red Neuronal\n(30 semillas)"],
        widths=0.35,
    )
    ndcg_pop = met_pop[f"@{k_p}"]["ndcg"]
    ndcg_svd = met_svd[f"@{k_p}"]["ndcg"]
    ax.axhline(ndcg_pop, color="#ff7f0e", linestyle="--", linewidth=1.8, label=f"Popularidad ({ndcg_pop:.4f})")
    ax.axhline(ndcg_svd, color="#2ca02c", linestyle="-.", linewidth=1.8, label=f"Colaborativo SVD ({ndcg_svd:.4f})")
    ax.set_title(f"Comparación de NDCG@{k_p} en prueba (variabilidad entre semillas)")
    ax.set_ylabel(f"NDCG@{k_p}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "m3_semillas_boxplot.png")
    plt.close(fig)

    # 5. Proyección 2D de embeddings de destinos (t-SNE) coloreada por Type
    perp = min(30, max(5, len(emb_destinos) // 4))
    coords = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto").fit_transform(emb_destinos)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    tipos = destinos["Type"].fillna("Other").astype(str)
    for t in sorted(tipos.unique()):
        mask = (tipos == t).to_numpy()
        ax.scatter(coords[mask, 0], coords[mask, 1], label=t, alpha=0.8, s=36)
    ax.set_title("Proyección t-SNE de embeddings aprendidos de destinos por categoría")
    ax.set_xlabel("Dimensión t-SNE 1")
    ax.set_ylabel("Dimensión t-SNE 2")
    ax.legend(title="Tipo de destino", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "m3_embeddings_destinos_2d.png")
    plt.close(fig)

    # 6. Diagrama esquemático de la arquitectura neuronal
    cfg_r = info_final["config_red"]
    dim_emb = cfg_r["dim_embedding"]
    capas = cfg_r["capas_ocultas"]
    n_usr = meta["n_usuarios"]
    n_dst = meta["n_destinos"]
    d_uf = meta["dim_user_feat"]
    d_df = meta["dim_dest_feat"]
    n_par = info_final["n_parametros"]

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.axis("off")
    cajas = [
        (0.05, 0.65, f"Usuario ID\nEmbedding({n_usr}, {dim_emb})"),
        (0.05, 0.20, f"Contenido Usuario ({d_uf})\nLinear -> ReLU ({dim_emb})"),
        (0.35, 0.65, f"Destino ID\nEmbedding({n_dst}, {dim_emb})"),
        (0.35, 0.20, f"Contenido Destino ({d_df})\nLinear -> ReLU ({dim_emb})"),
        (0.64, 0.42, f"Fusión [h_u, h_d, h_u⊙h_d]\nDim: {3 * dim_emb}\nMLP {capas} + LayerNorm + Dropout"),
        (0.88, 0.42, f"Logit -> σ(z)\nP(relevante)\nParams: {n_par:,}"),
    ]
    for x, y, txt in cajas:
        ax.text(
            x, y, txt, transform=ax.transAxes, fontsize=8.5, va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef5fc", edgecolor="#1f77b4", lw=1.2),
        )
    ax.set_title("Arquitectura del Recomendador Neuronal Híbrido (Dos Torres + Interacción)")
    fig.tight_layout()
    fig.savefig(fig_dir / "m3_arquitectura_red.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluación final y preguntas de negocio del Módulo 3.")
    agregar_argumentos(parser, "modulo3_recomendacion/configs/modelos.yaml")
    parser.add_argument("--datos-config", default="modulo3_recomendacion/configs/datos.yaml")
    args = parser.parse_args()

    cfg_mod = cargar_con_sets(args.config, args.sets)
    cfg_dat = cargar_con_sets(args.datos_config, [])
    asegurar_directorios(cfg_dat)

    inter, destinos, usuarios, X_user, X_dest, meta = cargar_dataset_procesado(cfg_dat)
    vistos_train, _, rel_test = construir_diccionarios_split(inter)
    ks = tuple(cfg_dat["evaluacion"]["ks"])
    k_p = int(cfg_dat["evaluacion"]["k_principal"])
    umbral_act = int(cfg_dat["evaluacion"]["umbral_actividad_alta"])

    models_dir = Path(cfg_dat["rutas"]["models_dir"])
    res_dir = Path(cfg_dat["rutas"]["resultados_dir"])

    pop_items = np.load(models_dir / "popularidad_scores.npy")
    scores_pop = np.tile(pop_items[None, :], (meta["n_usuarios"], 1))
    scores_svd = np.load(models_dir / "svd_predicciones.npy")
    scores_nn = np.load(models_dir / "red_hibrida_scores.npy")
    modelo_nn, info_final = cargar_modelo_final(models_dir, meta)

    met_pop = evaluar_ranking(scores_pop, vistos_train, rel_test, ks=ks)
    met_svd = evaluar_ranking(scores_svd, vistos_train, rel_test, ks=ks)
    met_nn = evaluar_ranking(scores_nn, vistos_train, rel_test, ks=ks)

    # 1. Desempeño por nivel de actividad (pocas vs muchas interacciones en train)
    usuarios_test = sorted(rel_test.keys())
    pocas_u = [u for u in usuarios_test if len(vistos_train.get(u, set())) < umbral_act]
    muchas_u = [u for u in usuarios_test if len(vistos_train.get(u, set())) >= umbral_act]
    segmentacion_actividad = {
        "pocas_interacciones": {
            "n_usuarios": len(pocas_u),
            "popularidad": evaluar_ranking(scores_pop, vistos_train, rel_test, ks=(k_p,), usuarios_subset=pocas_u)[f"@{k_p}"],
            "svd": evaluar_ranking(scores_svd, vistos_train, rel_test, ks=(k_p,), usuarios_subset=pocas_u)[f"@{k_p}"],
            "red_neuronal": evaluar_ranking(scores_nn, vistos_train, rel_test, ks=(k_p,), usuarios_subset=pocas_u)[f"@{k_p}"],
        },
        "muchas_interacciones": {
            "n_usuarios": len(muchas_u),
            "popularidad": evaluar_ranking(scores_pop, vistos_train, rel_test, ks=(k_p,), usuarios_subset=muchas_u)[f"@{k_p}"],
            "svd": evaluar_ranking(scores_svd, vistos_train, rel_test, ks=(k_p,), usuarios_subset=muchas_u)[f"@{k_p}"],
            "red_neuronal": evaluar_ranking(scores_nn, vistos_train, rel_test, ks=(k_p,), usuarios_subset=muchas_u)[f"@{k_p}"],
        },
    }

    # 2. Simulación de usuarios nuevos (cold-start: ocultando completamente el ID/historial del usuario)
    X_user_t = torch.tensor(X_user, dtype=torch.float32)
    X_dest_t = torch.tensor(X_dest, dtype=torch.float32)
    scores_cold_nn = modelo_nn.predecir_matriz_completa(X_user_t, X_dest_t, solo_contenido_usuario=True)
    cold_start_eval = {
        "estrategia_1_popularidad_global": evaluar_ranking(scores_pop, {}, rel_test, ks=(k_p,))[f"@{k_p}"],
        "estrategia_2_red_neuronal_preferencias": evaluar_ranking(scores_cold_nn, {}, rel_test, ks=(k_p,))[f"@{k_p}"],
    }

    # 3. Estimación de campaña promocional (1 destino promovido este mes)
    camp_cfg = cfg_mod["negocio"]["campana"]
    mejor_dest_idx = int(np.argmax(scores_nn.mean(axis=0)))
    mejor_dest_row = destinos.iloc[mejor_dest_idx]
    probs_dest = scores_nn[:, mejor_dest_idx]
    audiencia_afin = int((probs_dest >= float(camp_cfg["umbral_afinidad"])).sum())
    conv_esperadas = (
        audiencia_afin
        * float(camp_cfg["tasa_apertura"])
        * float(camp_cfg["tasa_conversion_base"])
        * float(camp_cfg["factor_afin_modelo"])
    )
    campana_res = {
        "destino_seleccionado": str(mejor_dest_row["Name"]),
        "tipo_destino": str(mejor_dest_row["Type"]),
        "estado": str(mejor_dest_row["State"]),
        "audiencia_objetivo_usuarios": audiencia_afin,
        "total_usuarios_catalogo": int(meta["n_usuarios"]),
        "conversiones_esperadas_mes": round(float(conv_esperadas), 1),
        "supuestos": camp_cfg,
    }

    # 4. 5 perfiles distintos de usuarios con historial y Top-K recomendado
    perfiles_ejemplo = []
    grupos_pref = usuarios.groupby("Preferences", dropna=False)
    # Solo hay 3 combinaciones de preferencias: se recorren por turnos y, dentro de cada una, se toman usuarios con
    # historiales de distinto tamaño (del más largo al más corto) hasta completar n_perfiles_ejemplo perfiles distintos.
    n_perf = int(cfg_mod["negocio"]["n_perfiles_ejemplo"])
    colas = []
    for _, grp in grupos_pref:
        idxs = [meta["user_to_idx"].get(str(int(uid))) for uid in grp["UserID"].tolist()]
        idxs = [u for u in idxs if u is not None and len(vistos_train.get(u, set())) > 0]
        colas.append(sorted(idxs, key=lambda u: (-len(vistos_train[u]), u)))
    candidatos_u, ronda = [], 0
    while len(candidatos_u) < n_perf and any(colas):
        cola = colas[ronda % len(colas)]
        if cola:
            candidatos_u.append(cola.pop(0) if ronda < len(colas) else cola.pop())   # primera ronda: historiales largos; después: cortos
        ronda += 1

    for u_idx in candidatos_u:
        u_row = usuarios.iloc[u_idx]
        hist_idx = sorted(vistos_train.get(u_idx, set()))
        hist_nombres = [
            f"{destinos.iloc[d]['Name']} ({destinos.iloc[d]['Type']})" for d in hist_idx[:5]
        ]
        sc = scores_nn[u_idx].copy()
        sc[hist_idx] = -np.inf
        top_k = np.argsort(-sc)[:k_p]
        # Deduplicar por nombre de destino al mostrar los Top-K de cada perfil
        vistos_nombres = set()
        recs_nombres = []
        for d in np.argsort(-sc):
            if d in hist_idx:
                continue
            nombre_d = str(destinos.iloc[d]["Name"])
            if nombre_d in vistos_nombres:
                continue
            vistos_nombres.add(nombre_d)
            recs_nombres.append({
                "DestinationID": int(destinos.iloc[d]["DestinationID"]),
                "destino": nombre_d,
                "tipo": str(destinos.iloc[d]["Type"]),
                "estado": str(destinos.iloc[d]["State"]),
                "score": round(float(scores_nn[u_idx, d]), 4),
            })
            if len(recs_nombres) >= k_p:
                break
        perfiles_ejemplo.append({
            "UserID": int(u_row["UserID"]),
            "Nombre": str(u_row["Name"]),
            "Preferencias": str(u_row["Preferences"]),
            "Adultos": int(u_row["NumberOfAdults"]),
            "Ninos": int(u_row["NumberOfChildren"]),
            "Historial_train": hist_nombres,
            f"Top_{k_p}_recomendados": recs_nombres,
        })

    # Extraer embeddings combinados de destinos para proyección 2D
    with torch.no_grad():
        d_ids = torch.arange(meta["n_destinos"])
        emb_destinos = modelo_nn.representar_destino(d_ids, X_dest_t).cpu().numpy()

    df_semillas = pd.read_csv(res_dir / "semillas_red_neuronal.csv")
    generar_todas_figuras(
        cfg_dat["rutas"]["figures_dir"],
        meta,
        info_final,
        met_pop,
        met_svd,
        met_nn,
        df_semillas,
        destinos,
        emb_destinos,
        ks,
        k_p,
    )

    reporte_eval = {
        "comparacion_test": {
            "Popularidad": met_pop,
            "Colaborativo_SVD": met_svd,
            "Red_Neuronal_Hibrida": met_nn,
        },
        "segmentacion_actividad": segmentacion_actividad,
        "cold_start_usuarios_nuevos": cold_start_eval,
        "campana_promocional": campana_res,
        "perfiles_ejemplo": perfiles_ejemplo,
    }
    guardar_json(reporte_eval, res_dir / "evaluacion_negocio.json")
    print("Evaluación final, simulación de negocio y 6 figuras generadas correctamente.")


if __name__ == "__main__":
    main()