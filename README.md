# Trabajo 3 — Redes neuronales para series de tiempo, imágenes y recomendación

**Sistema inteligente integrado para pronóstico de demanda, seguridad vial y recomendación en una empresa de transporte.**

Curso *Redes neuronales y algoritmos bioinspirados* — Universidad Nacional de Colombia, Facultad de Minas, 2026-02.

## Enlaces

| Entregable | Enlace |
|---|---|
| Reporte técnico (blog) | https://rpubs.com/juan0911miranda/Trabajo3RNA (fuente: [`blog/blog_trabajo3.Rmd`](blog/blog_trabajo3.Rmd); versión en Markdown: [`reporte/informe_final.md`](reporte/informe_final.md)) |
| Aplicación web | https://devsolidloper-redesneuronales-trabajo3-appapp-3d5pg8.streamlit.app/ (local: `streamlit run app/app.py`) |
| Video promocional | https://canva.link/bpgfo6vqn43mqgq |
| Videos de contribución individual | https://canva.link/pv66hs8upjegurm |

Los enlaces se mantienen en [`app/enlaces.yaml`](app/enlaces.yaml): de ahí los toman la aplicación, el reporte y el blog.
Para publicar el blog en RPubs: `python reporte/ensamblar.py` y luego `Rscript blog/publicar.R` (o abrir el `.Rmd` en RStudio, *Knit* y *Publish*).

## Equipo

| Nombre | Correo institucional |
|---|---|
| Tomás Gómez Cardona | tgomezc@unal.edu.co |
| Sebastián Ocampo Galvis | seocampog@unal.edu.co |
| Juan Felipe Miranda Arciniegas | jumirandaa@unal.edu.co |
| Ana Sofía Gómez Zapata | angomezz@unal.edu.co |
| Juan José Baena García | jubaenag@unal.edu.co |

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

Todos los comandos se lanzan desde la raíz del repositorio con el entorno activado. Los parámetros se cambian con
`--set clave.sub=valor` (repetible) o editando los YAML de `configs/`; nunca hace falta tocar el código.

### Aplicación web (un solo comando)

```bash
streamlit run app/app.py
```

Usa los modelos y resultados guardados; no reentrena. Los enlaces que muestra se editan en `app/enlaces.yaml`.

### Demostraciones (menos de 2 minutos cada una)

```bash
python modulo1_demanda/src/demo.py                 # ~10 s: ingenuo, Ridge y MLP; tabla comparativa y figura
python modulo2_conduccion/src/demo.py              # ~20 s: carga la red guardada y la evalúa en 300 imágenes de prueba
python -m modulo3_recomendacion.src.demo           # ~5 s: entrena la red del recomendador y reporta métricas
```

Ejemplos de cambio de parámetro en vivo:

```bash
python modulo1_demanda/src/demo.py --set mlp.unidades=16
python modulo1_demanda/src/negocio.py --set ocupacion_objetivo=0.7 --set planeacion.cuantil=puntual
python modulo2_conduccion/src/evaluar.py --set alertas.costo_distraccion_no_detectada=10
python -m modulo3_recomendacion.src.demo --set red_neuronal.dim_embedding=32
```

### Experimentos principales (un comando por módulo)

```bash
# Módulo 1: modelos base, búsqueda, 30 semillas, ablación, figuras y comparación (largo)
python modulo1_demanda/src/experimento.py
python modulo1_demanda/src/negocio.py              # preguntas de negocio: flota, conductores, valor del pronóstico (segundos)

# Módulo 2 (repetir buscar y semillas con --modelo transfer; detalles en modulo2_conduccion/README.md)
python modulo2_conduccion/src/entrenar.py --modelo logistica     # referencia
python modulo2_conduccion/src/buscar.py --modelo cnn_cero        # búsqueda aleatoria de hiperparámetros
python modulo2_conduccion/src/semillas.py --modelo cnn_cero --config modulo2_conduccion/configs/mejor_cnn_cero.yaml --n 30
python modulo2_conduccion/src/evaluar.py           # métricas, política de alertas, Grad-CAM y figuras (no reentrena)

# Módulo 3: datos -> referencias -> búsqueda -> 30 semillas -> evaluación y figuras
python -m modulo3_recomendacion.src.experimento
```

En equipos con GPU de Apple, el Módulo 2 entrena más rápido con `--set comun.dispositivo=mps --set comun.determinista=false`
(los resultados dejan de ser reproducibles bit a bit). Más detalles en el README de cada módulo.

## Reproducibilidad

- Semillas aleatorias fijas y documentadas en los archivos de configuración.
- Todos los parámetros se cambian desde la línea de comandos o desde `configs/`, sin editar el código fuente.
- Las figuras se regeneran desde el código.
