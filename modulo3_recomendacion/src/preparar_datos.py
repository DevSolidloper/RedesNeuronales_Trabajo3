"""Preparación de datos, perfilamiento EDA y partición sin fuga para el Módulo 3."""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from common.configuracion import agregar_argumentos, cargar_con_sets
from modulo3_recomendacion.src.comun import (
    asegurar_directorios,
    configurar_estilo_graficas,
    guardar_json,
)


def cargar_tablas_raw(cfg_datos):
    raw_dir = Path(cfg_datos["rutas"]["raw_dir"])
    archivos = cfg_datos["rutas"]["archivos_raw"]
    destinos = pd.read_csv(raw_dir / archivos["destinos"])
    usuarios = pd.read_csv(raw_dir / archivos["usuarios"])
    historial = pd.read_csv(raw_dir / archivos["historial"])
    resenas = pd.read_csv(raw_dir / archivos["resenas"])
    return destinos, usuarios, historial, resenas


def construir_interacciones(historial, resenas, fuente="combinado"):
    hist = historial.copy()
    hist["VisitDate"] = pd.to_datetime(hist["VisitDate"], errors="coerce")
    hist = hist.rename(columns={"ExperienceRating": "Rating"})
    hist["Fuente"] = "historial"
    hist["Orden"] = hist["VisitDate"].astype("int64")

    res = resenas.copy()
    res["VisitDate"] = pd.NaT
    res["Fuente"] = "resenas"
    # Las reseñas sin fecha se ubican antes del historial fechado para no contaminar el último evento temporal
    res["Orden"] = -1_000_000_000_000_000_000 + res["ReviewID"].astype("int64")

    cols = ["UserID", "DestinationID", "Rating", "VisitDate", "Fuente", "Orden"]
    if fuente == "historial":
        df = hist[cols].copy()
    else:
        df = pd.concat([res[cols], hist[cols]], ignore_index=True)

    df = df.dropna(subset=["UserID", "DestinationID", "Rating"]).copy()
    df["UserID"] = df["UserID"].astype(int)
    df["DestinationID"] = df["DestinationID"].astype(int)
    df["Rating"] = df["Rating"].astype(float)

    # Deduplicar pares (UserID, DestinationID) conservando el registro más reciente/completo
    df = df.sort_values(["UserID", "Orden"]).drop_duplicates(
        subset=["UserID", "DestinationID"], keep="last"
    ).reset_index(drop=True)
    return df


def particionar_por_usuario(interacciones, umbral_relevancia=3, min_inter=2, semilla=42):
    """Partición Leave-One-Out secuencial por usuario:
    - Para usuarios con >= 3 interacciones positivas: antepenúltimas -> train, penúltima -> val, última -> test.
    - Para usuarios con 2 interacciones positivas: primera -> train, segunda -> test.
    - Para usuarios con <= 1 interacción positiva o negativas: todas -> train.
    Ninguna interacción de val o test aparece en train.
    """
    rng = np.random.default_rng(semilla)
    df = interacciones.copy()
    df["Relevante"] = (df["Rating"] >= umbral_relevancia).astype(int)

    # Desempate determinista cuando Orden coincide
    df["Desempate"] = rng.random(len(df))
    df = df.sort_values(["UserID", "Orden", "Desempate"]).reset_index(drop=True)

    splits = np.full(len(df), "train", dtype=object)

    for uid, grupo in df.groupby("UserID", sort=False):
        pos_idx = grupo.index[grupo["Relevante"] == 1].to_numpy()
        if len(pos_idx) >= max(3, min_inter + 1):
            splits[pos_idx[-1]] = "test"
            splits[pos_idx[-2]] = "val"
        elif len(pos_idx) == 2 and min_inter <= 2:
            splits[pos_idx[-1]] = "test"

    df["split"] = splits
    return df.drop(columns=["Desempate"])


def codificar_contenido(usuarios, destinos, train_df):
    """Genera matrices de características de usuario y destino ajustando estadísticos solo con train."""
    u = usuarios.sort_values("UserID").reset_index(drop=True).copy()
    d = destinos.sort_values("DestinationID").reset_index(drop=True).copy()

    # Mapeo contiguo 0..N-1
    user_ids = u["UserID"].astype(int).tolist()
    dest_ids = d["DestinationID"].astype(int).tolist()
    user_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    dest_to_idx = {did: i for i, did in enumerate(dest_ids)}

    # --- Características de usuario ---
    prefs_series = u["Preferences"].fillna("").astype(str)
    tokens_pref = sorted({
        t.strip() for fila in prefs_series for t in fila.split(",") if t.strip()
    })
    pref_mat = np.zeros((len(u), len(tokens_pref)), dtype=np.float32)
    for i, fila in enumerate(prefs_series):
        for t in fila.split(","):
            t = t.strip()
            if t in tokens_pref:
                pref_mat[i, tokens_pref.index(t)] = 1.0

    gender_dummies = pd.get_dummies(u["Gender"].fillna("Unknown"), prefix="gender", dtype=np.float32)
    num_u = u[["NumberOfAdults", "NumberOfChildren"]].fillna(0).to_numpy(dtype=np.float32)
    u_mean = num_u.mean(axis=0, keepdims=True)
    u_std = np.where(num_u.std(axis=0, keepdims=True) < 1e-6, 1.0, num_u.std(axis=0, keepdims=True))
    num_u_norm = (num_u - u_mean) / u_std

    # Estadísticas históricas del usuario calculadas SOLO sobre train_df
    train_u_stats = (
        train_df.groupby("UserID")
        .agg(n_train=("Rating", "count"), mean_rating=("Rating", "mean"))
        .reindex(user_ids)
    )
    n_train_u = np.log1p(train_u_stats["n_train"].fillna(0).to_numpy(dtype=np.float32))[:, None]
    mean_r_u = (train_u_stats["mean_rating"].fillna(train_df["Rating"].mean()).to_numpy(dtype=np.float32) / 5.0)[:, None]

    X_user = np.hstack([pref_mat, gender_dummies.to_numpy(dtype=np.float32), num_u_norm, n_train_u, mean_r_u]).astype(np.float32)
    cols_user = (
        [f"pref_{t}" for t in tokens_pref]
        + list(gender_dummies.columns)
        + ["adults_z", "children_z", "log_n_train", "mean_rating_norm"]
    )

    # --- Características de destino ---
    type_dummies = pd.get_dummies(d["Type"].fillna("Other"), prefix="type", dtype=np.float32)
    state_dummies = pd.get_dummies(d["State"].fillna("Other"), prefix="state", dtype=np.float32)
    season_dummies = pd.get_dummies(d["BestTimeToVisit"].fillna("All"), prefix="season", dtype=np.float32)

    pop = d[["Popularity"]].fillna(d["Popularity"].median()).to_numpy(dtype=np.float32)
    pop_norm = (pop - pop.mean()) / (pop.std() + 1e-6)

    # Popularidad empírica en entrenamiento (sin fuga de val/test)
    train_d_stats = (
        train_df.groupby("DestinationID")
        .agg(n_train=("Rating", "count"), mean_rating=("Rating", "mean"))
        .reindex(dest_ids)
    )
    n_train_d = np.log1p(train_d_stats["n_train"].fillna(0).to_numpy(dtype=np.float32))[:, None]
    mean_r_d = (train_d_stats["mean_rating"].fillna(train_df["Rating"].mean()).to_numpy(dtype=np.float32) / 5.0)[:, None]

    X_dest = np.hstack([
        type_dummies.to_numpy(dtype=np.float32),
        state_dummies.to_numpy(dtype=np.float32),
        season_dummies.to_numpy(dtype=np.float32),
        pop_norm,
        n_train_d,
        mean_r_d,
    ]).astype(np.float32)
    cols_dest = (
        list(type_dummies.columns)
        + list(state_dummies.columns)
        + list(season_dummies.columns)
        + ["popularity_z", "log_n_train_dest", "mean_rating_dest_norm"]
    )

    meta = {
        "n_usuarios": len(user_ids),
        "n_destinos": len(dest_ids),
        "user_ids": user_ids,
        "dest_ids": dest_ids,
        "user_to_idx": {str(k): v for k, v in user_to_idx.items()},
        "dest_to_idx": {str(k): v for k, v in dest_to_idx.items()},
        "tokens_preferencias": tokens_pref,
        "cols_user": cols_user,
        "cols_dest": cols_dest,
        "dim_user_feat": int(X_user.shape[1]),
        "dim_dest_feat": int(X_dest.shape[1]),
    }
    return X_user, X_dest, meta


def generar_figuras_eda(interacciones, destinos, usuarios, figures_dir):
    configurar_estilo_graficas()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Cola larga por destino
    conteo_dest = interacciones.groupby("DestinationID").size().sort_values(ascending=False).to_numpy()
    axes[0].plot(np.arange(1, len(conteo_dest) + 1), conteo_dest, color="#1f77b4", linewidth=1.8)
    axes[0].fill_between(np.arange(1, len(conteo_dest) + 1), conteo_dest, alpha=0.2, color="#1f77b4")
    axes[0].set_title("Distribución de interacciones por destino (cola larga)")
    axes[0].set_xlabel("Destinos ordenados por popularidad")
    axes[0].set_ylabel("Número de interacciones")

    # Distribución por usuario
    conteo_usr = interacciones.groupby("UserID").size().to_numpy()
    axes[1].hist(conteo_usr, bins=min(25, max(5, int(conteo_usr.max()))), color="#2ca02c", edgecolor="white", alpha=0.85)
    axes[1].set_title("Distribución de interacciones por usuario")
    axes[1].set_xlabel("Interacciones por usuario")
    axes[1].set_ylabel("Cantidad de usuarios")

    fig.tight_layout()
    fig.savefig(Path(figures_dir) / "m3_cola_larga_interacciones.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Prepara datos y particiones sin fuga del Módulo 3.")
    agregar_argumentos(parser, "modulo3_recomendacion/configs/datos.yaml")
    args = parser.parse_args()

    cfg = cargar_con_sets(args.config, args.sets)
    asegurar_directorios(cfg)

    destinos, usuarios, historial, resenas = cargar_tablas_raw(cfg)
    prep_cfg = cfg["preprocesamiento"]
    inter = construir_interacciones(historial, resenas, fuente=prep_cfg["fuente_interacciones"])
    inter_split = particionar_por_usuario(
        inter,
        umbral_relevancia=prep_cfg["umbral_relevancia"],
        min_inter=prep_cfg["min_interacciones_usuario"],
        semilla=prep_cfg["semilla_particion"],
    )

    train_df = inter_split[inter_split["split"] == "train"].copy()
    X_user, X_dest, meta = codificar_contenido(usuarios, destinos, train_df)

    # Agregar índices contiguos
    u_map = {int(k): v for k, v in meta["user_to_idx"].items()}
    d_map = {int(k): v for k, v in meta["dest_to_idx"].items()}
    inter_split["user_idx"] = inter_split["UserID"].map(u_map)
    inter_split["dest_idx"] = inter_split["DestinationID"].map(d_map)
    inter_split = inter_split.dropna(subset=["user_idx", "dest_idx"]).copy()
    inter_split["user_idx"] = inter_split["user_idx"].astype(int)
    inter_split["dest_idx"] = inter_split["dest_idx"].astype(int)

    proc_dir = Path(cfg["rutas"]["processed_dir"])
    inter_split.to_csv(proc_dir / "m3_interacciones.csv", index=False)
    destinos.sort_values("DestinationID").to_csv(proc_dir / "m3_destinos.csv", index=False)
    usuarios.sort_values("UserID").to_csv(proc_dir / "m3_usuarios.csv", index=False)
    np.save(proc_dir / "m3_X_user.npy", X_user)
    np.save(proc_dir / "m3_X_dest.npy", X_dest)

    n_u, n_d = meta["n_usuarios"], meta["n_destinos"]
    densidad = len(inter_split) / max(1, n_u * n_d)
    conteo_u = inter_split.groupby("UserID").size()
    conteo_d = inter_split.groupby("DestinationID").size()
    top10_share = float(conteo_d.sort_values(ascending=False).head(max(1, int(0.1 * len(conteo_d)))).sum() / len(inter_split))

    resumen = {
        "n_usuarios_catalogo": n_u,
        "n_destinos_catalogo": n_d,
        "n_filas_historial_raw": int(len(historial)),
        "n_filas_resenas_raw": int(len(resenas)),
        "n_interacciones_unicas": int(len(inter_split)),
        "escala_calificaciones": [float(inter_split["Rating"].min()), float(inter_split["Rating"].max())],
        "densidad_matriz": round(densidad, 6),
        "usuarios_con_interacciones": int(inter_split["UserID"].nunique()),
        "destinos_con_interacciones": int(inter_split["DestinationID"].nunique()),
        "prop_usuarios_pocas_interacciones_lt5": round(float((conteo_u < 5).mean()), 4),
        "concentracion_top10_destinos": round(top10_share, 4),
        "conteo_splits": inter_split["split"].value_counts().to_dict(),
        "diagnostico_sintetico": {
            "es_sintetico": True,
            "evidencia": [
                "Correos electrónicos de plantilla (@example.com) y nombres repetidos (p. ej. 'Kavya' en múltiples UserID).",
                "Textos de reseña cortos y repetitivos ('Incredible monument!', 'Loved the beaches!').",
                "Distribución aproximadamente uniforme de interacciones entre usuarios y destinos en lugar de una ley de potencias natural pronunciada.",
            ],
        },
        **meta,
    }
    guardar_json(resumen, proc_dir / "m3_meta.json")
    guardar_json(resumen, Path(cfg["rutas"]["resultados_dir"]) / "resumen_datos.json")
    generar_figuras_eda(inter_split, destinos, usuarios, cfg["rutas"]["figures_dir"])
    print(f"Datos preparados: {len(inter_split)} interacciones únicas | {n_u} usuarios | {n_d} destinos | densidad={densidad:.5f}")


if __name__ == "__main__":
    main()