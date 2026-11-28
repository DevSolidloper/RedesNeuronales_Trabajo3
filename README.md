# Trabajo 3 — Redes neuronales para series de tiempo, imágenes y recomendación

**Sistema inteligente integrado para pronóstico de demanda, seguridad vial y recomendación en una empresa de transporte.**

Curso *Redes neuronales y algoritmos bioinspirados* — Universidad Nacional de Colombia, Facultad de Minas, 2026-02.

## Enlaces

| Entregable | Enlace |
|---|---|
| Reporte técnico (blog) | _pendiente_ |
| Aplicación web | _pendiente_ |
| Video promocional | _pendiente_ |
| Videos de contribución individual | _pendiente_ |

## Equipo

| Integrante | Rol principal |
|---|---|
| Sebastián Ocampo Galvis | _por definir_ |

## Estructura del repositorio

```
.
├── modulo1_demanda/          # Pronóstico de demanda y planeación de la operación
├── modulo2_conduccion/       # Clasificación de conducción distractiva
├── modulo3_recomendacion/    # Recomendación de destinos de viaje
│   ├── configs/              # Archivos de configuración (hiperparámetros, parámetros operativos, semillas)
│   ├── data/raw/             # Datos originales descargados (NO versionados)
│   ├── data/processed/       # Datos procesados que usan los modelos (versionados)
│   ├── models/               # Modelos entrenados guardados
│   ├── figures/              # Figuras regeneradas desde el código
│   └── src/                  # Código del módulo
├── common/                   # Utilidades compartidas (semillas, métricas, gráficas)
├── app/                      # Aplicación web que integra los tres módulos
└── reporte/                  # Reporte técnico, uso de IA y cacería de la alucinación
```

## Datos

| Módulo | Conjunto | Fuente |
|---|---|---|
| 1 | Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera | Superintendencia de Transporte, datos.gov.co |
| 1 | Codificación DIVIPOLA | DANE |
| 2 | Multi-Class Driver Behavior Image Dataset (Afridi et al., 2024) | Mendeley Data, DOI 10.17632/mzb4b6dff3.1 |
| 3 | Travel Recommendation Dataset (India Travel Recommender System Dataset) | Kaggle, Aman Mehra |

Los datos crudos (`data/raw/`) no se versionan. Los datos procesados sí, para que la ejecución no dependa de internet. Cada módulo documentará cómo descargar y procesar sus datos.

## Instalación

Se usa **Python 3.14.5**; las versiones de las dependencias están fijadas en `requirements.txt`.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Ejecución

**Módulo 1 (parte básica: datos, series diarias, anomalías y reporte descriptivo):**

```bash
python modulo1_demanda/src/preparar_datos.py --config modulo1_demanda/configs/datos.yaml
# sin volver a consultar la API:
python modulo1_demanda/src/preparar_datos.py --config modulo1_demanda/configs/datos.yaml --sin-descarga
```

Más detalles en `modulo1_demanda/README.md`.

_Por completar: comandos de los modelos y experimentos de cada módulo, modo de demostración (< 2 min) y comando para levantar la aplicación._

## Reproducibilidad

- Semillas aleatorias fijas y documentadas en los archivos de configuración.
- Todos los parámetros se cambian desde la línea de comandos o desde `configs/`, sin editar el código fuente.
- Las figuras se regeneran desde el código.
