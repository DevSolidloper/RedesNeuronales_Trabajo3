"""Búsqueda aleatoria de hiperparámetros con presupuesto explícito para el Módulo 3."""
import argparse
import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from common.configuracion import agregar_argumentos, cargar_con_sets, guardar_yaml
from common.reproducibilidad import Cronometro
from modulo3_recomendacion.src.comun import asegurar_directorios, configurar_estilo_graficas, guardar_json
from modulo3_recomendacion.src.entrenar import cargar_dataset_procesado, entrenar_red_neuronal


def main():
    parser = argparse.ArgumentParser(description="Búsqueda aleatoria de hiperparámetros para Red Neuronal Híbrida.")
    agregar_argumentos(parser, "modulo3_recomendacion/configs/modelos.yaml")
    parser.add_argument("--datos-config", default="modulo3_recomendacion/configs/datos.yaml")
    args = parser.parse_args()

    cfg_mod = cargar_con_sets(args.config, args.sets)
    cfg_dat = cargar_con_sets(args.datos_config, [])
    asegurar_directorios(cfg_dat)

    inter, _, _, X_user, X_dest, meta = cargar_dataset_procesado(cfg_dat)
    k_p = int(cfg_dat["evaluacion"]["k_principal"])
    busq = cfg_mod["busqueda"]
    presupuesto = int(busq["presupuesto_configs"])
    espacio = busq["espacio"]
    rng = np.random.default_rng(int(busq["semilla_busqueda"]))

    registros = []
    mejor_cfg = None
    mejor_score = -1.0
    crono_total = Cronometro()

    with crono_total("busqueda"):
        for idx in range(1, presupuesto + 1):
            cand = copy.deepcopy(cfg_mod["red_neuronal"])
            cand["epocas_max"] = int(busq["epocas_busqueda"])
            cand["dim_embedding"] = int(rng.choice(espacio["dim_embedding"]))
            cand["capas_ocultas"] = list(espacio["capas_ocultas"][int(rng.integers(0, len(espacio["capas_ocultas"])))])
            cand["dropout"] = float(rng.choice(espacio["dropout"]))
            cand["weight_decay"] = float(rng.choice(espacio["weight_decay"]))
            cand["lr"] = float(rng.choice(espacio["lr"]))
            cand["negativos_por_positivo"] = int(rng.choice(espacio["negativos_por_positivo"]))

            _, _, info = entrenar_red_neuronal(
                inter, X_user, X_dest, meta, cand,
                semilla=int(cfg_mod["semilla_base"]) + idx,
                ks=(k_p,),
                k_principal=k_p,
            )
            m_val = info["metricas_val"][f"@{k_p}"]
            fila = {
                "config_id": idx,
                "dim_embedding": cand["dim_embedding"],
                "capas_ocultas": str(cand["capas_ocultas"]),
                "dropout": cand["dropout"],
                "weight_decay": cand["weight_decay"],
                "lr": cand["lr"],
                "negativos_por_positivo": cand["negativos_por_positivo"],
                "n_parametros": info["n_parametros"],
                "mejor_epoca": info["mejor_epoca"],
                "tiempo_segundos": info["tiempo_segundos"],
                f"ndcg_val@{k_p}": m_val["ndcg"],
                f"recall_val@{k_p}": m_val["recall"],
                f"precision_val@{k_p}": m_val["precision"],
            }
            registros.append(fila)
            if m_val["ndcg"] > mejor_score:
                mejor_score = m_val["ndcg"]
                mejor_cfg = copy.deepcopy(cand)
                mejor_cfg["epocas_max"] = int(cfg_mod["red_neuronal"]["epocas_max"])

    df_busq = pd.DataFrame(registros).sort_values(f"ndcg_val@{k_p}", ascending=False)
    res_dir = Path(cfg_dat["rutas"]["resultados_dir"])
    df_busq.to_csv(res_dir / "busqueda_red_neuronal.csv", index=False)

    cfg_mejor_full = copy.deepcopy(cfg_mod)
    cfg_mejor_full["red_neuronal"] = mejor_cfg
    guardar_yaml(
        cfg_mejor_full,
        "modulo3_recomendacion/configs/mejor_red.yaml",
        encabezado=f"Mejor configuración encontrada en búsqueda aleatoria ({presupuesto} configs).",
    )
    guardar_json({
        "metodo": "Búsqueda aleatoria uniforme sobre espacio discreto de hiperparámetros",
        "presupuesto_configs": presupuesto,
        "tiempo_total_segundos": round(crono_total.tiempos["busqueda"], 3),
        "mejor_ndcg_val": round(float(mejor_score), 5),
        "mejor_red": mejor_cfg,
    }, res_dir / "presupuesto_busqueda.json")

    configurar_estilo_graficas()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    df_ord = df_busq.sort_values("config_id")
    ax.plot(df_ord["config_id"], df_ord[f"ndcg_val@{k_p}"], marker="o", linestyle="--", color="#1f77b4", alpha=0.8)
    ax.plot(df_ord["config_id"], df_ord[f"ndcg_val@{k_p}"].cummax(), color="#d62728", linewidth=2, label="Mejor acumulado")
    ax.set_title(f"Búsqueda aleatoria de hiperparámetros ({presupuesto} configuraciones)")
    ax.set_xlabel("Configuración evaluada")
    ax.set_ylabel(f"NDCG@{k_p} en validación")
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(cfg_dat["rutas"]["figures_dir"]) / "m3_busqueda_hiperparametros.png")
    plt.close(fig)
    print(f"Búsqueda finalizada ({presupuesto} configs en {crono_total.tiempos['busqueda']:.1f}s) | Mejor NDCG@{k_p} val={mejor_score:.4f}")


if __name__ == "__main__":
    main()