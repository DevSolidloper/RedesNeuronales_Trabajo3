"""Une reporte/partes/*.md en reporte/informe_final.md y completa las cifras de las semillas del Módulo 2
desde modulo2_conduccion/resultados/modelos/semillas_cnn_cero.csv.   Uso: python reporte/ensamblar.py
"""
import re
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
partes = sorted((RAIZ / "reporte" / "partes").glob("*.md"))
texto = "\n".join(p.read_text(encoding="utf-8").rstrip() + "\n" for p in partes)


def es(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


f = RAIZ / "modulo2_conduccion" / "resultados" / "modelos" / "semillas_cnn_cero.csv"
if f.exists():
    s = pd.read_csv(f)
    n, t, v = len(s), s["prueba_f1_macro"], s["validacion_f1_macro"]
    completas = "las 30 semillas previstas" if n >= 30 else f"{n} semillas de las 30 previstas (las demás no alcanzaron a terminar antes de la entrega)"
    parrafo = (f"**Variabilidad entre semillas.** Repetimos la configuración de la CNN con {completas}. El F1 macro de prueba fue "
               f"**{es(t.mean())} ± {es(t.std(ddof=1))}** (mejor {es(t.max())}, peor {es(t.min())}) y el de validación {es(v.mean())} ± {es(v.std(ddof=1))}; "
               f"cada corrida tardó en promedio {s['tiempo_s'].mean():.0f} s (Figura 21). Estas corridas se hicieron en la GPU de un portátil Apple, sin algoritmos "
               "deterministas, mientras que la de la Tabla 5 (semilla 42) se hizo en CPU. La corrida de la Tabla 5 queda en el extremo alto de la distribución: "
               "el desempeño típico de esta red es menor que el de esa corrida, y la dispersión es del mismo orden que la distancia entre la CNN y los otros modelos.\n\n"
               "![Figura 21](../modulo2_conduccion/figures/m2_semillas_boxplot.png)\n"
               "*Figura 21. F1 macro de prueba de la CNN entre semillas, frente a la regresión logística. Fuente: elaboración propia.*")
    texto = texto.replace("{{M2_SEMILLAS}}", parrafo)
    texto = texto.replace("{{M2_N}}", str(n)).replace("{{M2_MIN}}", es(t.min(), 2)).replace("{{M2_MAX}}", es(t.max(), 2))
else:
    texto = texto.replace("{{M2_SEMILLAS}}", "_Las corridas con varias semillas no se completaron._")

# Las tablas de los módulos 2 y 3 se numeran después de las del módulo 1 (que usa las tablas 2 a 6).
ini = texto.index("## 4. Módulo 2")
cabeza, cola = texto[:ini], texto[ini:]
cola = re.sub(r"Tabla (\d+)", lambda m: f"Tabla {int(m.group(1)) + 3}" if 4 <= int(m.group(1)) <= 9 else m.group(0), cola)
texto = cabeza + cola
# Las figuras se renumeran en el orden en que aparecen (las menciones "Figura N" y "Figuras N y M" se actualizan igual).
orden = re.findall(r"!\[Figura (\d+)\]", texto)
mapa = {viejo: str(i + 1) for i, viejo in enumerate(orden)}
texto = re.sub(r"(Figuras? )(\d+)( y )(\d+)", lambda m: m.group(1) + mapa.get(m.group(2), m.group(2)) + m.group(3) + mapa.get(m.group(4), m.group(4)), texto)
texto = re.sub(r"(Figura )(\d+)(?! y \d)", lambda m: m.group(1) + mapa.get(m.group(2), m.group(2)), texto)
pendientes = re.findall(r"\{\{[A-Z0-9_]+\}\}", texto)
(RAIZ / "reporte" / "informe_final.md").write_text(texto, encoding="utf-8")
print(f"informe_final.md: {len(texto.split())} palabras, {texto.count('![Figura')} figuras, {len(set(re.findall(r'Tabla (\d+)\.', texto)))} tablas; marcas sin completar: {pendientes}")
