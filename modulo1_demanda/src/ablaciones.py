"""Ablaciones del MLP: pérdida puntual (poisson vs mse) y uso del rezago anual (con/sin/ocultándolo al entrenar).

- ablacion_perdida: mejor config de mlp (configs/mejor_mlp.yaml), `ablacion_perdida.n_semillas` semillas por pérdida,
  evaluadas en prueba (también se guardan validación y fuera de tiempo). -> resultados/ablacion_perdida.csv
- experimento_rezago: MLP con la config base y las variantes de `experimento_rezago.variantes`, con las primeras
  `experimento_rezago.n_semillas` semillas, en prueba y fuera de tiempo. -> resultados/experimento_rezago.csv
  Hipótesis: en 2025 el rezago anual nunca está disponible (falta 2024) y en entrenamiento solo faltaba en 2021 (demanda baja),
  así que la bandera de disponibilidad puede actuar como "estamos en 2021".

Uso: python modulo1_demanda/src/ablaciones.py --que {perdida,rezago}
"""
import argparse
from pathlib import Path

import pandas as pd

import comun
import semillas as sem
from common import configuracion


def _guardar(cfg, df, nombre):
    res = comun.RAIZ / cfg["salidas"]["dir_resultados"]
    res.mkdir(parents=True, exist_ok=True)
    df.to_csv(res / nombre, index=False, encoding="utf-8")


def ablacion_perdida(cfg_mejor):
    n = int(cfg_mejor["ablacion_perdida"]["n_semillas"])
    seeds = cfg_mejor["semillas"]["lista"][:n]
    partes = []
    for puntual in ("poisson", "mse"):
        df, _, pared = sem.correr_semillas(cfg_mejor, "mlp", seeds, extra={"perdida.puntual": puntual})
        df.insert(0, "perdida_puntual", puntual)
        df["tiempo_pared_s"] = pared
        partes.append(df)
        print(f"  ablación pérdida {puntual}: {n} semillas en {pared:.0f} s", flush=True)
    df = pd.concat(partes, ignore_index=True)
    _guardar(cfg_mejor, df, "ablacion_perdida.csv")
    return df


def experimento_rezago(cfg):
    ce = cfg["experimento_rezago"]
    seeds = cfg["semillas"]["lista"][:int(ce["n_semillas"])]
    partes = []
    for v in ce["variantes"]:
        df, _, pared = sem.correr_semillas(cfg, "mlp", seeds, extra=v["sets"])
        df.insert(0, "variante", v["nombre"])
        partes.append(df)
        print(f"  rezago {v['nombre']}: {len(seeds)} semillas en {pared:.0f} s", flush=True)
    df = pd.concat(partes, ignore_index=True)
    _guardar(cfg, df, "experimento_rezago.csv")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--que", required=True, choices=["perdida", "rezago"])
    configuracion.agregar_argumentos(ap, None)
    a = ap.parse_args(argv)
    por_defecto = "modulo1_demanda/configs/" + ("mejor_mlp.yaml" if a.que == "perdida" else "modelos.yaml")
    ruta = Path(a.config or por_defecto)
    cfg = configuracion.cargar_con_sets(ruta if ruta.is_absolute() else comun.RAIZ / ruta, a.sets)
    print((ablacion_perdida if a.que == "perdida" else experimento_rezago)(cfg).groupby(
        "perdida_puntual" if a.que == "perdida" else "variante")[["prueba_MASE", "prueba_sesgo"]].mean())


if __name__ == "__main__":
    main()
