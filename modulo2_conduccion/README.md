# Módulo 2 – Clasificación de conducción distractiva

Fase 1: datos (descarga, inventario, versión reducida, duplicados, partición sin fuga, análisis descriptivo).
Fase 2a: marco de entrenamiento, modelo de referencia, atajo por metadatos y benchmark de costo en CPU.

## Comandos

Desde la raíz del repositorio (entorno `.venv`):

```
# Fase 1 (todo el flujo; --sin-descarga si el zip ya está descomprimido)
.venv\Scripts\python.exe modulo2_conduccion\src\preparar_datos.py [--sin-descarga]

# Fase 2a
.venv\Scripts\python.exe modulo2_conduccion\src\atajo_metadatos.py
.venv\Scripts\python.exe modulo2_conduccion\src\entrenar.py --modelo logistica     # referencia
.venv\Scripts\python.exe modulo2_conduccion\src\entrenar.py --modelo cnn_cero
.venv\Scripts\python.exe modulo2_conduccion\src\entrenar.py --modelo transfer [--set transfer.base=resnet18 --set entrenamiento.epocas=8]
.venv\Scripts\python.exe modulo2_conduccion\src\benchmark.py [--rapido] [--condicion cpu_libre]
.venv\Scripts\python.exe modulo2_conduccion\src\demo.py
```

Todos aceptan `--config` y (los de la Fase 2a) `--set clave.sub=valor` (usa `common/configuracion.py`). Parámetros en `configs/datos.yaml` (Fase 1) y `configs/modelos.yaml` (Fase 2a). Cada corrida escribe `resultados/modelos/<nombre>/` con `config.yaml`, `historia.json`, `metricas.json`, `matriz_confusion_*.csv`, `probabilidades_*.csv` y `log.txt` (una línea por época, con flush).

## Fuentes

- Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-Class Driver Behavior Image Dataset* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1 (publicado el 2024-11-15 según la API de Mendeley; CC BY 4.0).
- Afridi, A. S., Kafy, A., Moon, M. N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, Article 111529. https://doi.org/10.1016/j.dib.2025.111529 (PMCID PMC12019831; CC BY 4.0 según el XML de Europe PMC; publicado el 2025-04-04).
- Nota sobre nombres: Mendeley lista "Arafat Sahin Afridi", "Arafath Kafy", "Ms. Nazmun Nessa Moon" y "Md. Shahriar Shakil"; el XML de Europe PMC trae la tercera autora como "Ms Nazmun Nessa Moon" con iniciales "MNN" (el "Ms" quedó dentro del nombre de pila). Por eso las iniciales difieren entre las dos referencias (N. N. en el dataset, M. N. N. en el artículo, tal como las da cada fuente). Los números de volumen (60) y artículo (111529) vienen del XML; el XML no trae número de fascículo.
- Pesos preentrenados ImageNet de torchvision (V1), descargados a `models/preentrenados/` (no versionado).

## Salidas de datos

| Archivo | Contenido |
|---|---|
| `data/raw/` | zip y carpeta descomprimida (4,8 GB, no versionado) |
| `data/processed/m2_inventario.csv` | una fila por imagen legible: id, ruta original, clase, formato, EXIF, sha256, brillo, contraste, nitidez, ruta procesada, `grupo_id` |
| `data/processed/m2_inventario_excluidos.csv` | 10 archivos del zip rellenos de ceros (ilegibles) |
| `data/processed/imagenes/<clase>/<id>.jpg` | versión reducida (lado mayor 320 px, JPEG 90), 190 MB; se versiona |
| `data/processed/m2_pares_similares.csv` | pares candidatos por señal (sha256, pHash, embedding, EXIF) con umbrales de exploración (pHash <= 6, coseno >= 0.93) |
| `data/processed/m2_particion.csv` | id, clase, grupo_id, particion |
| `data/processed/m2_phash.npy` | pHash de 64 bits (original y espejo); se versiona. `m2_embeddings.npy` (ResNet-18, 15 MB) es regenerable y no se versiona |
| `resultados/resumen_datos.md` | resumen descriptivo, comparación de umbrales e hipótesis (generadas a partir de las cifras) |
| `resultados/comparacion_umbrales.csv`, `umbral_elegido.json`, `verificacion_fuga.json` | elección del umbral y verificación de fuga |
| `figures/m2_*.png` | clases, particiones, iluminación, ejemplos, pares duplicados (con el umbral elegido), verificación de fuga |

Mapeo de carpetas a clases: `safe_driving`→`conduccion_segura`, `turning`→`giro`, `texting_phone`→`escribir_telefono`, `talking_phone`→`hablar_telefono`, `other_activities`→`otros`.

## Decisiones de datos y partición

- **Archivos ilegibles.** 10 imágenes (6 de `otros`, 4 de `giro`) son archivos con ceros y se excluyen: 7276 de las 7286 declaradas en el artículo (los conteos por clase coinciden con el artículo; el zip no contiene copias aumentadas almacenadas).
- **Resolución.** El artículo dice 400x600; el zip es sobre todo 640x480 (91 %) con 32 resoluciones distintas y 200 PNG.
- **Duplicados.** Casi no hay copias exactas (0 sha256 repetidos); el dataset está formado por fotogramas muy parecidos de las mismas sesiones. Se evalúan combinaciones de umbrales (pHash con espejo / coseno ResNet-18 / ráfaga EXIF <= 2 s) y los grupos son componentes conexas.
- **Partición más estricta.** Se comparan cinco combinaciones, de la más protectora (agrupa más pares) a la menos: (6, 0.93), (4, 0.93), (6, 0.95), (4, 0.95), (2, 0.97). Los grupos con más del 15 % del dataset van completos a entrenamiento y el resto se reparte por grupos con estratificación hasta 70/15/15. Se elige la primera factible (validación y prueba >= 12 %, >= 100 imágenes por clase en ambas, error por clase <= 3 puntos): **pHash <= 4 y coseno >= 0.95** (tabla completa en `resultados/resumen_datos.md`). Con ella no hay pares sobre esos umbrales entre particiones; el mínimo entre particiones es Hamming 6 y coseno 0.950, es decir, queda similitud residual por debajo del umbral (mismo conductor en otra sesión), que sin identificador de conductor no se puede eliminar.
- **Costo de la elección.** El mayor grupo (3015 imágenes, 41 % del dataset) va completo a entrenamiento: entrenamiento contiene una agrupación grande de escenas parecidas y validación/prueba se toman de las demás sesiones. Con (2, 0.97) quedaría un grupo máximo de 329 pero habría pares con Hamming 4–6 entre particiones.
- **Split aleatorio por imagen (comparación).** 80/10/10 con semilla 42: miles de pares sobre el umbral cruzan particiones (ver `verificacion_fuga.json`).
- **Semillas.** Partición 42, partición aleatoria 42, figura de pares 7, ejemplos 11, entrenamiento 42 (todas en config).

## Fase 2a: marco de entrenamiento

- **Entrada.** Imagen cuadrada de `lado` px. Por defecto *letterbox* (se reduce la imagen completa y se rellena con el color medio): el 91 % son 4:3 horizontales, hay verticales de teléfono y 16:9, y el teléfono o la mano pueden estar cerca de los bordes, que un recorte central podría eliminar. Cuesta ~25 % de píxeles de relleno. `recorte_central` y `deformar` quedan como opciones.
- **Normalización** ImageNet. **Aumento** por lote (rotación hasta 8°, zoom 0.9-1.1, traslación, brillo, contraste, saturación). **Sin volteo horizontal por defecto**: invierte el lado del conductor y de la mano que sostiene el teléfono y puede confundir el giro; queda como opción (`aumento.volteo_horizontal`).
- **Modelos.** `cnn_cero`: bloques conv-BN-ReLU-pool con profundidad y anchura configurables, global average pooling y dropout. `transfer`: `mobilenet_v3_small|large`, `efficientnet_b0` o `resnet18` preentrenadas con número configurable de bloques descongelados y lr distinto para base y cabeza; los bloques congelados quedan en modo eval (BatchNorm incluido). `logistica`: regresión logística multinomial sobre características de la misma base congelada, extraídas una vez sin aumento (C elegido en validación por F1 macro).
- **Por qué redes livianas.** El caso de uso es la detección en cómputo embebido dentro del vehículo (CPU o acelerador pequeño, baja latencia y consumo): MobileNetV3 y EfficientNet-B0 tienen pocos parámetros y FLOPs, y ResNet-18 sirve de referencia. El benchmark mide el costo real en esta CPU.
- **Entrenamiento.** Entropía cruzada (pesos por clase opcionales), AdamW o SGD, scheduler coseno o ReduceLROnPlateau, parada temprana por F1 macro de validación, mejor época restaurada.

## Resultados de la Fase 2a (partición elegida; semilla 42; una corrida cada uno)

| Modelo | Exactitud val | F1 macro val | Exactitud prueba | F1 macro prueba |
|---|---|---|---|---|
| Azar estratificado (prueba) | – | – | 0.206 | 0.202 |
| Atajo por metadatos (regresión logística) | 0.224 | 0.131 | 0.286 | 0.240 |
| Logística sobre mobilenet_v3_large congelada (160 px) | 0.491 | 0.507 | 0.486 | 0.483 |
| `cnn_cero` (128 px, 15 épocas, mejor época 11) | 0.742 | 0.740 | 0.657 | 0.653 |
| `transfer` mobilenet_v3_large (160 px, 2 bloques, 8 épocas máx., parada en la 6; mejor época 2) | 0.614 | 0.634 | 0.510 | 0.522 |

Tiempos (CPU compartida con otro proceso): logística 140 s; `cnn_cero` 13,3 min de entrenamiento (~55 s/época); `transfer` 17,5 min (140-280 s/época según la carga del otro proceso). `transfer` se limitó a 8 épocas porque con la CPU compartida 15 épocas habrían pasado de ~25 min.

Lectura (a confirmar con más semillas): el atajo por metadatos está apenas por encima del azar en prueba y no en validación, así que no parece un atajo fuerte; `transfer` no supera a `cnn_cero` con esta configuración (la validación es muy ruidosa y la parada temprana lo detuvo pronto), por lo que conviene repetir con varias semillas y lr/bloques distintos antes de concluir.

## Benchmark de costo (CPU)

`resultados/modelos/benchmark_costo.csv` (imágenes por segundo en paso de entrenamiento y en inferencia, tiempo por época y de una corrida de 15 épocas). **Medido con CPU compartida** (otro proceso ocupaba la CPU al 100 %), por lo que los tiempos están inflados; las filas de `cnn_cero` son de una arquitectura previa (4 etapas 32-256, más costosa que la actual de 5 etapas 16-256). Para repetirlo con la máquina libre: `benchmark.py --condicion cpu_libre` (o `--rapido` para una versión de ~2 min).

## Búsqueda, semillas, evaluación final, alertas e interpretabilidad

```bash
python modulo2_conduccion/src/buscar.py --modelo cnn_cero       # búsqueda aleatoria -> configs/mejor_cnn_cero.yaml
python modulo2_conduccion/src/buscar.py --modelo transfer       # ídem -> configs/mejor_transfer.yaml
python modulo2_conduccion/src/semillas.py --modelo cnn_cero --config modulo2_conduccion/configs/mejor_cnn_cero.yaml --n 30
python modulo2_conduccion/src/semillas.py --modelo transfer --config modulo2_conduccion/configs/mejor_transfer.yaml --n 30
python modulo2_conduccion/src/entrenar.py --modelo logistica    # referencia
python modulo2_conduccion/src/evaluar.py                        # con el modelo guardado; no reentrena
```

- `buscar.py`: la configuración 0 es la base de `configs/modelos.yaml` y las demás se muestrean de `busqueda.espacios`; cada una se
  entrena con `busqueda.epocas` épocas y se compara por F1 macro de validación. Registra `resultados/modelos/busqueda_<modelo>.csv`
  y `presupuesto_busqueda.json` (configuraciones y tiempo) y dibuja `figures/m2_busqueda.png`. Presupuesto usado: 4 configuraciones
  de la CNN y 16 del ajuste fino. `--desde-csv` cierra una búsqueda con las configuraciones ya registradas.
- `semillas.py`: 30 semillas de la configuración final; cada una se registra al terminar (se puede reanudar). El modelo final
  (`models/m2_<modelo>.pt` y `resultados/modelos/<modelo>/`) es el de la semilla con la mediana del F1 de validación.
- `transfer_cache.py`: ajuste fino sobre activaciones en caché (`transfer.cache_activaciones`): los bloques congelados se evalúan una
  vez y solo se entrenan los bloques finales. Idéntico al modelo completo en inferencia; sin aumento de datos sobre la imagen.
- `evaluar.py`: métricas por clase, matriz de confusión, falsas alarmas y distracciones no detectadas por cada 1.000 imágenes
  según el umbral (se elige en validación con los costos de `alertas`), 10 aciertos y 10 errores con Grad-CAM, curvas de
  aprendizaje y diagrama de la arquitectura. Salidas en `resultados/modelos/` (`evaluacion_final.md`, `alertas_umbrales.csv`,
  `umbral_alerta.json`) y en `figures/`.
- `inferencia.py`: carga del modelo, preparación de una imagen y Grad-CAM; lo usan `evaluar.py` y la aplicación.
- `diagnostico.py --paso {lote,pesos,logistica}`: comprobaciones del pipeline (los pesos de ImageNet cargan, la normalización
  coincide con la oficial y las características son las de torchvision).

Las búsquedas y las semillas se corrieron con `--set comun.dispositivo=mps --set comun.determinista=false` (GPU de Apple): las
semillas están fijas y documentadas, pero en ese dispositivo las operaciones no son deterministas bit a bit. En CPU
(`comun.dispositivo=cpu`, valor por defecto) el entrenamiento es determinista y más lento.

`resultados/umbral_elegido.json` es el umbral de **deduplicación** de imágenes (pHash y coseno), no el de alerta.
