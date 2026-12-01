"""Recorre las imágenes originales y genera el inventario m2_inventario.csv (metadatos, EXIF y descriptores de calidad)."""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import barra, cargar_config, normalizar_nombre, parser, ruta

TAG_MAKE, TAG_MODEL, TAG_ORIENT, TAG_IFD_EXIF, TAG_FECHA_ORIG = 271, 272, 274, 0x8769, 36867


def _analizar(args):
    """Procesa un archivo: devuelve el diccionario de metadatos y descriptores."""
    p, lado_calidad = args
    try:
        return _analizar_ok(p, lado_calidad)
    except Exception as e:   # archivo corrupto o ilegible: se excluye y se reporta
        return {"error": type(e).__name__}


def _analizar_ok(p, lado_calidad):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    reg = {"sha256": h.hexdigest(), "tamano_bytes": Path(p).stat().st_size}
    with Image.open(p) as im:
        reg["formato"] = im.format
        ex = im.getexif()
        reg["exif_make"] = str(ex.get(TAG_MAKE, "")).strip() or None
        reg["exif_model"] = str(ex.get(TAG_MODEL, "")).strip() or None
        reg["exif_orientacion"] = ex.get(TAG_ORIENT)
        try:
            reg["exif_fecha_original"] = ex.get_ifd(TAG_IFD_EXIF).get(TAG_FECHA_ORIG)
        except Exception:
            reg["exif_fecha_original"] = None
        im = ImageOps.exif_transpose(im).convert("RGB")   # dimensiones tras corregir orientación
    reg["ancho"], reg["alto"] = im.size
    reg["orientacion"] = "vertical" if im.height > im.width else ("horizontal" if im.width > im.height else "cuadrada")
    im.thumbnail((lado_calidad, lado_calidad))
    L = np.asarray(im.convert("L"), dtype=np.float32)
    reg["brillo"] = float(L.mean())
    reg["contraste"] = float(L.std())
    reg["nitidez"] = float(ndimage.laplace(L).var())
    return reg


def main():
    args = parser(__doc__).parse_args()
    cfg = cargar_config(args.config)
    raiz_img = ruta(cfg, "raw") / cfg["rutas"]["carpeta_descomprimida"]
    mapeo = cfg["clases"]["mapeo_carpetas"]
    exts = {e.lower() for e in cfg["clases"]["extensiones"]}

    archivos, sin_mapear = [], set()
    for p in sorted(raiz_img.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        rel = p.relative_to(raiz_img)
        clase = None
        for parte in reversed(rel.parts[:-1]):          # carpeta más cercana a la imagen que esté en el mapeo
            if normalizar_nombre(parte) in mapeo:
                clase = mapeo[normalizar_nombre(parte)]
                carpeta = parte
                break
        if clase is None:
            sin_mapear.add(str(rel.parent))
            continue
        archivos.append((p, rel.as_posix(), clase, carpeta))
    if sin_mapear:
        raise SystemExit(f"Carpetas sin mapeo de clase (añadir a clases.mapeo_carpetas): {sorted(sin_mapear)}")
    if not archivos:
        raise SystemExit(f"No se encontraron imágenes en {raiz_img}")

    print("[inventario] mapeo carpeta -> clase (conteo de imágenes):")
    mp = pd.DataFrame([(a[3], a[2]) for a in archivos], columns=["carpeta", "clase"]).value_counts()
    for (carp, cl), n in mp.items():
        print(f"    {carp!r:25} -> {cl:18} {n}")

    lado = cfg["calidad"]["lado_max_calidad"]
    regs = []
    with ProcessPoolExecutor(cfg["calidad"]["hilos"]) as ex:
        for i, r in enumerate(ex.map(_analizar, [(a[0], lado) for a in archivos], chunksize=16), 1):
            regs.append(r)
            if i % 100 == 0 or i == len(archivos):
                barra(i, len(archivos), "  analizando")
    malos = [(a[1], a[2], r["error"]) for a, r in zip(archivos, regs) if "error" in r]
    if malos:
        ex_df = pd.DataFrame(malos, columns=["ruta_relativa", "clase", "error"])
        ex_df.to_csv(ruta(cfg, "excluidos", crear=True), index=False)
        print(f"[inventario] AVISO: {len(malos)} archivos ilegibles excluidos (ver {ruta(cfg, 'excluidos')}):")
        print(ex_df["clase"].value_counts().to_string())
    ok = [i for i, r in enumerate(regs) if "error" not in r]
    archivos = [archivos[i] for i in ok]
    regs = [regs[i] for i in ok]
    df = pd.DataFrame(regs)
    df.insert(0, "ruta_relativa", [a[1] for a in archivos])
    df.insert(1, "clase", [a[2] for a in archivos])
    df.insert(0, "id", [f"{c}_{n:05d}" for c, n in zip(df["clase"], df.groupby("clase").cumcount())])
    df["ruta_procesada"] = [f"imagenes/{c}/{i}.jpg" for c, i in zip(df["clase"], df["id"])]  # relativa a data/processed
    salida = ruta(cfg, "inventario", crear=True)
    df.to_csv(salida, index=False)
    print(f"[inventario] {len(df)} imágenes -> {salida}")
    print(df["clase"].value_counts().to_string())


if __name__ == "__main__":
    main()
