# modulo3_recomendacion/src/demo.py
"""Demostración en vivo del Módulo 3 (< 2 minutos) con soporte de sobreescritura por --set."""
import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from common.configuracion import agregar_argumentos, aplicar_sets, cargar_yaml
from modulo3_recomendacion.src.entrenar import cargar_dataset_procesado, entrenar_red_neuronal
from modulo3_recomendacion.src.preparar_datos import main as preparar_main


def main():
    parser = argparse.ArgumentParser(description="Demo rápida en vivo del Módulo 3 (< 2 min).")
    agregar_argumentos(parser, "modulo3_recomendacion/configs/modelos.yaml")
    parser.add_argument("--datos-config", default="modulo3_recomendacion/configs/datos.yaml")
    args = parser.parse_args()

    cfg_base = cargar_yaml(args.config)
    # Aplicar primero demo.sobreescribir y LUEGO args.sets para que el profesor tenga prioridad en vivo
    cfg_demo = aplicar_sets(cfg_base, cfg_base.get("demo", {}).get("sobreescribir", []))
    cfg_mod = aplicar_sets(cfg_demo, args.sets)
    cfg_dat = cargar_yaml(args.datos_config)

    proc_dir = Path(cfg_dat["rutas"]["processed_dir"])
    if not (proc_dir / "m3_interacciones.csv").exists():
        sys.argv = ["preparar_datos.py", "--config", args.datos_config]
        preparar_main()

    inter, _, _, X_user, X_dest, meta = cargar_dataset_procesado(cfg_dat)
    ks = tuple(cfg_dat["evaluacion"]["ks"])
    k_p = int(cfg_dat["evaluacion"]["k_principal"])

    _, _, info = entrenar_red_neuronal(
        inter, X_user, X_dest, meta, cfg_mod["red_neuronal"],
        semilla=int(cfg_mod["semilla_base"]), ks=ks, k_principal=k_p
    )
    m = info["metricas_test"][f"@{k_p}"]
    print(
        f"[DEMO M3] Tiempo: {info['tiempo_segundos']}s | Params: {info['n_parametros']} | "
        f"Precision@{k_p}: {m['precision']:.4f} | Recall@{k_p}: {m['recall']:.4f} | "
        f"NDCG@{k_p}: {m['ndcg']:.4f} | Cobertura: {m['cobertura']:.4f}"
    )


if __name__ == "__main__":
    main()