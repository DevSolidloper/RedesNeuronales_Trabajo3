"""Benchmark de costo en CPU: imágenes por segundo en entrenamiento (forward + backward + paso del optimizador) y en inferencia.

Mide cnn_cero a varios tamaños y cada base preentrenada con 0, 1 y 2 bloques descongelados. Usa pesos aleatorios
(el costo no depende de los pesos) y entradas aleatorias. Estima el tiempo por época y de una corrida completa.
"""
import copy
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import RAIZ
from datos_imagenes import argumentos, cargar_configs, tabla_datos
from modelos import CNNCero, ModeloTransfer

sys.path.insert(0, str(RAIZ))
from common.reproducibilidad import contar_parametros, fijar_semilla  # noqa: E402


def medir(modelo, lado, batch, calentamiento, pasos, entrenable=True):
    """(imágenes/s en un paso de entrenamiento, imágenes/s en inferencia)."""
    x = torch.randn(batch, 3, lado, lado)
    y = torch.randint(0, 5, (batch,))
    params = [p for p in modelo.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    crit = nn.CrossEntropyLoss()
    modelo.train()
    for i in range(calentamiento + pasos):
        if i == calentamiento:
            t0 = time.perf_counter()
        loss = crit(modelo(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    ips_train = batch * pasos / (time.perf_counter() - t0)
    modelo.eval()
    with torch.no_grad():
        for i in range(calentamiento + pasos):
            if i == calentamiento:
                t0 = time.perf_counter()
            modelo(x)
    ips_inf = batch * pasos / (time.perf_counter() - t0)
    return ips_train, ips_inf


def main():
    ap = argumentos(__doc__)
    ap.add_argument("--rapido", action="store_true", help="subconjunto reducido (benchmark.rapido en la config) para una medición de ~1-2 min")
    ap.add_argument("--condicion", default="sin_declarar", choices=["sin_declarar", "cpu_compartida", "cpu_libre"],
                    help="condición de la máquina durante la medición; se guarda en el CSV")
    ap.add_argument("--salida", default=None, help="nombre del CSV de salida (defecto: benchmark_costo.csv, o benchmark_costo_rapido.csv con --rapido)")
    args = ap.parse_args()
    cfg, cfg_datos = cargar_configs(args)
    b = dict(cfg["benchmark"])
    if args.rapido:
        b.update(b["rapido"])
    fijar_semilla(cfg["comun"]["semilla"], cfg["comun"]["determinista"])
    torch.set_num_threads(cfg["comun"]["hilos"])
    df = tabla_datos(cfg_datos)
    n_tr, n_va, n_te = [int((df["particion"] == p).sum()) for p in ("entrenamiento", "validacion", "prueba")]
    c = cfg["cnn_cero"]
    filas = []

    def registrar(nombre, base, lado, bloques, modelo):
        ips_t, ips_i = medir(modelo, lado, b["batch"], b["pasos_calentamiento"], b["pasos_medicion"])
        t_ep = n_tr / ips_t + n_va / ips_i                      # una época: entrenamiento + evaluación en validación
        filas.append({"modelo": nombre, "base": base, "lado": lado, "bloques_descongelados": bloques,
                      "parametros_entrenables": contar_parametros(modelo), "ips_entrenamiento": round(ips_t, 1), "ips_inferencia": round(ips_i, 1),
                      "ms_por_imagen_inferencia": round(1000 / ips_i, 1), "min_por_epoca": round(t_ep / 60, 2), "condicion": args.condicion,
                      f"min_corrida_{b['epocas_estimadas']}_epocas": round((b["epocas_estimadas"] * t_ep + n_te / ips_i) / 60, 1)})
        print(f"  {nombre} {base} lado={lado} bloques={bloques}: {ips_t:.0f} img/s entren., {ips_i:.0f} img/s inferencia -> {t_ep / 60:.2f} min/época", flush=True)

    for lado in b["cnn_cero_lados"]:
        registrar("cnn_cero", "-", lado, "-", CNNCero(5, c["canales"], c["ancho_mult"], c["convs_por_etapa"], c["kernel"], c["dropout"]))
    for base in b["bases"]:
        for lado in b["lados_transfer"]:
            for k in b["bloques"]:
                registrar("transfer", base, lado, k, ModeloTransfer(base, 5, k, cfg["transfer"]["dropout"], preentrenado=False))
    t = pd.DataFrame(filas)
    carpeta = RAIZ / cfg["rutas"]["resultados"]
    carpeta.mkdir(parents=True, exist_ok=True)
    salida = carpeta / (args.salida or ("benchmark_costo_rapido.csv" if args.rapido else "benchmark_costo.csv"))
    t.to_csv(salida, index=False)
    print(f"[benchmark] {salida} (condición: {args.condicion}; hilos torch={cfg['comun']['hilos']}) (entrenamiento={n_tr}, validación={n_va}, prueba={n_te} imágenes; batch={b['batch']}, hilos={cfg['comun']['hilos']})")


if __name__ == "__main__":
    main()
