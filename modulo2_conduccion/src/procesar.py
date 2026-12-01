"""Genera la versión reducida (lado mayor = lado_max, JPEG) de cada imagen para versionar en git."""
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import abrir_imagen, barra, cargar_config, parser, ruta


def _reducir(args):
    origen, destino, lado, calidad = args
    im = abrir_imagen(origen)
    im.thumbnail((lado, lado), Image.LANCZOS)   # preserva la relación de aspecto
    destino.parent.mkdir(parents=True, exist_ok=True)
    im.save(destino, "JPEG", quality=calidad)
    return im.size


def tamano_mb(carpeta):
    return sum(f.stat().st_size for f in carpeta.rglob("*.jpg")) / 1e6


def generar(cfg, df, lado):
    pc = cfg["procesamiento"]
    base = ruta(cfg, "procesado")
    raiz_img = ruta(cfg, "raw") / cfg["rutas"]["carpeta_descomprimida"]
    tareas = [(raiz_img / r, base / p, lado, pc["calidad_jpeg"]) for r, p in zip(df["ruta_relativa"], df["ruta_procesada"])]
    tams = []
    with ProcessPoolExecutor(pc["hilos"]) as ex:
        for i, t in enumerate(ex.map(_reducir, tareas, chunksize=16), 1):
            tams.append(t)
            if i % 100 == 0 or i == len(tareas):
                barra(i, len(tareas), f"  reduciendo a {lado}px")
    return tams


def main():
    args = parser(__doc__).parse_args()
    cfg = cargar_config(args.config)
    pc = cfg["procesamiento"]
    df = pd.read_csv(ruta(cfg, "inventario"))
    carpeta = ruta(cfg, "imagenes_procesadas")
    lado = pc["lado_max"]
    tams = generar(cfg, df, lado)
    mb = tamano_mb(carpeta)
    print(f"[procesar] lado_max={lado}: {mb:.1f} MB")
    if mb > pc["tamano_max_carpeta_mb"]:
        lado = pc["lado_max_alternativo"]
        print(f"[procesar] supera {pc['tamano_max_carpeta_mb']} MB; se reprocesa con lado_max={lado}")
        shutil.rmtree(carpeta)
        tams = generar(cfg, df, lado)
        mb = tamano_mb(carpeta)
        print(f"[procesar] lado_max={lado}: {mb:.1f} MB")
    df["ancho_proc"], df["alto_proc"] = zip(*tams)
    df["lado_max_proc"] = lado
    df.to_csv(ruta(cfg, "inventario"), index=False)
    print(f"[procesar] {len(df)} imágenes en {carpeta} ({mb:.1f} MB); inventario actualizado (id -> ruta_relativa original)")


if __name__ == "__main__":
    main()
