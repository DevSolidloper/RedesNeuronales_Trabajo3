"""Corre toda la Fase 1 del Módulo 2: descargar -> inventario -> procesar -> duplicados -> particion -> figura_pares -> verificar_fuga -> describir."""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import parser

PASOS = ["descargar", "inventario", "procesar", "duplicados", "particion", "figura_pares", "verificar_fuga", "describir"]


def main():
    p = parser(__doc__)
    p.add_argument("--sin-descarga", action="store_true", help="omite el paso de descarga (el zip ya está descomprimido)")
    args = p.parse_args()
    aqui = Path(__file__).resolve().parent
    for paso in PASOS:
        if paso == "descargar" and args.sin_descarga:
            continue
        t0 = time.time()
        print(f"\n===== {paso} =====", flush=True)
        r = subprocess.run([sys.executable, str(aqui / f"{paso}.py"), "--config", args.config])
        if r.returncode != 0:
            raise SystemExit(f"El paso '{paso}' falló (código {r.returncode})")
        print(f"----- {paso}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
