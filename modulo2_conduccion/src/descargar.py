"""Descarga el dataset (zip de Mendeley, con reanudación y verificación SHA-256), lo descomprime y descarga el artículo."""
import hashlib
import sys
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_config, parser, ruta


def sha256_archivo(p, bloque):
    h = hashlib.sha256()
    total = p.stat().st_size
    leido = 0
    with open(p, "rb") as f:
        while True:
            b = f.read(bloque)
            if not b:
                break
            h.update(b)
            leido += len(b)
            print(f"\r  verificando hash: {100 * leido / total:5.1f}%", end="", flush=True)
    print()
    return h.hexdigest()


def url_descarga(cfg):
    f = cfg["fuente"]
    r = requests.get(f["url_lista_archivos"], timeout=f["timeout_s"])
    r.raise_for_status()
    for a in r.json():
        if a["filename"] == f["nombre_zip"]:
            return a["content_details"]["download_url"]
    raise RuntimeError("No se encontró el zip en la lista de archivos de Mendeley")


def descargar_con_reanudacion(url, destino, total, cfg):
    f = cfg["fuente"]
    for intento in range(f["reintentos"]):
        actual = destino.stat().st_size if destino.exists() else 0
        if actual >= total:
            return
        try:
            cab = {"Range": f"bytes={actual}-"} if actual else {}
            t0, base = time.time(), actual
            with requests.get(url, headers=cab, stream=True, timeout=f["timeout_s"]) as r:
                if r.status_code == 200 and actual:   # el servidor ignoró Range: reiniciar
                    actual = 0
                    base = 0
                elif r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                with open(destino, "ab" if actual else "wb") as out:
                    for b in r.iter_content(f["tam_bloque_bytes"]):
                        out.write(b)
                        actual += len(b)
                        vel = (actual - base) / max(time.time() - t0, 1e-6) / 1e6
                        print(f"\r  descargando: {100 * actual / total:5.1f}% ({actual / 1e6:.0f}/{total / 1e6:.0f} MB, {vel:.1f} MB/s)", end="", flush=True)
            print()
        except (requests.RequestException, RuntimeError) as e:
            espera = f["espera_base_s"] * 2 ** intento
            print(f"\n  intento {intento + 1}/{f['reintentos']} falló ({e}); reanudando en {espera}s", flush=True)
            time.sleep(espera)


def descargar_articulo(cfg):
    a, f = cfg["articulo"], cfg["fuente"]
    carpeta = ruta(cfg, "fuentes")
    carpeta.mkdir(parents=True, exist_ok=True)
    r = requests.get(a["url_xml"], timeout=f["timeout_s"])
    r.raise_for_status()
    if "creativecommons.org/licenses/by/4.0" not in r.text:
        print("  AVISO: el XML no declara licencia CC BY 4.0; no se guarda.")
        return
    (carpeta / a["archivo_xml"]).write_text(r.text, encoding="utf-8")
    m = requests.get(a["url_metadatos"], timeout=f["timeout_s"])
    m.raise_for_status()
    (carpeta / a["archivo_json"]).write_text(m.text, encoding="utf-8")
    print(f"  artículo guardado en {carpeta} (licencia CC BY 4.0)")


def main():
    args = parser(__doc__).parse_args()
    cfg = cargar_config(args.config)
    f = cfg["fuente"]
    raw = ruta(cfg, "raw")
    raw.mkdir(parents=True, exist_ok=True)
    zip_p = raw / f["nombre_zip"]
    destino = raw / cfg["rutas"]["carpeta_descomprimida"]
    marca = destino / ".extraido_ok"

    print("[descargar] artículo")
    descargar_articulo(cfg)

    if marca.exists():
        print("[descargar] dataset ya descomprimido; nada que hacer.")
        return
    ok = False
    if zip_p.exists() and zip_p.stat().st_size == f["tamano_esperado_bytes"]:
        ok = sha256_archivo(zip_p, f["tam_bloque_bytes"]) == f["sha256_esperado"]
    if not ok:
        print("[descargar] descargando zip")
        descargar_con_reanudacion(url_descarga(cfg), zip_p, f["tamano_esperado_bytes"], cfg)
        h = sha256_archivo(zip_p, f["tam_bloque_bytes"])
        if h != f["sha256_esperado"]:
            zip_p.unlink()
            raise RuntimeError(f"SHA-256 no coincide ({h}); se borró el zip, vuelva a ejecutar")
    print("[descargar] SHA-256 verificado; descomprimiendo")
    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_p) as z:
        miembros = z.namelist()
        for i, m in enumerate(miembros, 1):
            z.extract(m, destino)
            if i % 500 == 0 or i == len(miembros):
                print(f"\r  extrayendo {i}/{len(miembros)}", end="", flush=True)
    print()
    marca.write_text("ok\n")
    print("[descargar] listo")


if __name__ == "__main__":
    main()
