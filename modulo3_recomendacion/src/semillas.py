"""Ejecución con 30 semillas independientes de la red neuronal final y selección del modelo mediano."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from common.configuracion import agregar_argumentos, cargar_con_sets
from modulo3_recomendacion.src.comun import asegurar_directorios, guardar_json
from modulo3_recomendacion.src.entrenar import cargar_dataset_procesado, entrenar_red_neuronal


def main():
    parser = argparse.ArgumentParser(description="Corre 30 semillas independientes de la red neuronal del Módulo 3.")
    agregar_argumentos(parser, "modulo3_recomendacion/configs/mejor_red.yaml")
    parser.add_argument("--datos-config", default="modulo3_recomendacion/configs/datos.yaml")
    parser.add_argument("--n-semillas", type=int, default=30)
    args = parser.parse_args()

    ruta_cfg = args.config if Path(args.config).exists() else "modulo3_recomendacion/configs/modelos.yaml"
    cfg_mod = cargar_con_sets(ruta_cfg, args.sets)
    cfg_dat = cargar_con_sets(args.datos_config, [])
    asegurar_directorios(cfg_dat)

    inter, _, _, X_user, X_dest, meta = cargar_dataset_procesado(cfg_dat)
    ks = tuple(cfg_dat["evaluacion"]["ks"])
    k_p = int(cfg_dat["evaluacion"]["k_principal"])
    semillas = cfg_mod["semillas_30"][: args.n_semillas]

    filas = []
    artefactos = []
    for s in semillas:
        modelo, scores, info = entrenar_red_neuronal(
            inter, X_user, X_dest, meta, cfg_mod["red_neuronal"],
            semilla=int(s), ks=ks, k_principal=k_p
        )
        m_val = info["metricas_val"][f"@{k_p}"]
        m_test = info["metricas_test"][f"@{k_p}"]
        filas.append({
            "semilla": int(s),
            "n_parametros": info["n_parametros"],
            "mejor_epoca": info["mejor_epoca"],
            "tiempo_segundos": info["tiempo_segundos"],
            f"ndcg_val@{k_p}": m_val["ndcg"],
            f"precision_test@{k_p}": m_test["precision"],
            f"recall_test@{k_p}": m_test["recall"],
            f"ndcg_test@{k_p}": m_test["ndcg"],
            f"cobertura_test@{k_p}": m_test["cobertura"],
            f"gini_test@{k_p}": m_test["gini_concentracion"],
        })
        artefactos.append((m_val["ndcg"], int(s), modelo, scores, info))

    df = pd.DataFrame(filas)
    res_dir = Path(cfg_dat["rutas"]["resultados_dir"])
    df.to_csv(res_dir / "semillas_red_neuronal.csv", index=False)

    # Seleccionar la corrida mediana en validación para evitar sesgo optimista al desplegar
    artefactos.sort(key=lambda x: x[0])
    _, sem_mediana, mod_final, scores_final, info_final = artefactos[len(artefactos) // 2]

    models_dir = Path(cfg_dat["rutas"]["models_dir"])
    torch.save(mod_final.state_dict(), models_dir / "red_hibrida_final.pt")
    np.save(models_dir / "red_hibrida_scores.npy", scores_final)
    guardar_json({
        "semilla_seleccionada_mediana_val": sem_mediana,
        "config_red": cfg_mod["red_neuronal"],
        "n_parametros": info_final["n_parametros"],
        "curvas_modelo_final": info_final["curvas"],
        "metricas_val_modelo_final": info_final["metricas_val"],
        "metricas_test_modelo_final": info_final["metricas_test"],
    }, models_dir / "red_hibrida_final.json")

    resumen_est = {}
    for col in [f"precision_test@{k_p}", f"recall_test@{k_p}", f"ndcg_test@{k_p}", f"cobertura_test@{k_p}", "tiempo_segundos"]:
        resumen_est[col] = {
            "media": round(float(df[col].mean()), 5),
            "std": round(float(df[col].std(ddof=1)) if len(df) > 1 else 0.0, 5),
            "mejor": round(float(df[col].max()), 5),
            "peor": round(float(df[col].min()), 5),
        }
    guardar_json({
        "n_semillas": len(semillas),
        "n_parametros": int(df["n_parametros"].iloc[0]),
        "estadisticas": resumen_est,
    }, res_dir / "resumen_semillas.json")
    print(
        f"30 semillas completadas | NDCG@{k_p} test: {resumen_est[f'ndcg_test@{k_p}']['media']:.4f} "
        f"± {resumen_est[f'ndcg_test@{k_p}']['std']:.4f} | Modelo final guardado (semilla {sem_mediana})"
    )


if __name__ == "__main__":
    main()