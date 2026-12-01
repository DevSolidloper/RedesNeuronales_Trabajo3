"""Demo (< 2 minutos): carga el modelo guardado (o entrena uno muy pequeño si no hay) y lo evalúa en un subconjunto de prueba."""
import copy
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ
from datos_imagenes import Normalizar, argumentos, cargar_configs, cargar_particiones
from entrenar import entrenar_red, predecir
from metricas import evaluar
from modelos import construir

sys.path.insert(0, str(RAIZ))
from common.reproducibilidad import fijar_semilla  # noqa: E402


def main():
    args = argumentos(__doc__).parse_args()
    cfg, cfg_datos = cargar_configs(args)
    d = cfg["demo"]
    fijar_semilla(cfg["comun"]["semilla"], cfg["comun"]["determinista"])
    torch.set_num_threads(cfg["comun"]["hilos"])
    t0 = time.perf_counter()
    ruta_modelo = RAIZ / cfg["rutas"]["modelos"] / f"m2_{d['modelo']}.pt"
    if not ruta_modelo.exists():
        if not d["entrenar_si_falta"]:
            raise SystemExit(f"No existe {ruta_modelo} y demo.entrenar_si_falta es false")
        r = d["entrenamiento_rapido"]
        print(f"[demo] no hay modelo guardado; se entrena una cnn_cero pequeña ({r['n_imagenes']} imágenes por partición, {r['epocas']} épocas, {r['lado']} px)")
        c = copy.deepcopy(cfg)
        c["cnn_cero"]["lado"], c["entrenamiento"]["epocas"] = r["lado"], r["epocas"]
        entrenar_red(c, cfg_datos, "cnn_cero", "demo_cnn", max_por_particion=r["n_imagenes"], preentrenado=False)
        ruta_modelo = RAIZ / cfg["rutas"]["modelos"] / "m2_demo_cnn.pt"
    ck = torch.load(ruta_modelo, map_location="cpu", weights_only=False)
    c = ck["config"]
    modelo = construir(c, ck["modelo"], len(ck["clases"]), preentrenado=False)
    modelo.load_state_dict(ck["state_dict"])
    datos = cargar_particiones(c, cfg_datos, ck["lado"], ["prueba"], max_por_particion=d["n_imagenes"], semilla=d["semilla"])["prueba"]
    norm = Normalizar(c["entrada"]["media"], c["entrada"]["desviacion"])
    t1 = time.perf_counter()
    proba, _ = predecir(modelo, datos, norm, 64)
    t2 = time.perf_counter()
    m = evaluar(datos.y.numpy(), proba, ck["clases"])
    print(f"[demo] modelo {ruta_modelo.name} ({ck['modelo']}, {ck['lado']} px) sobre {len(datos)} imágenes de prueba")
    print(f"[demo] exactitud {m['exactitud']:.4f}, F1 macro {m['f1_macro']:.4f}; inferencia {len(datos) / (t2 - t1):.0f} img/s")
    for c_, v in m["por_clase"].items():
        print(f"   {c_:18s} precisión {v['precision']:.3f} sensibilidad {v['sensibilidad']:.3f} (n={v['n']})")
    print(f"[demo] tiempo total {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
