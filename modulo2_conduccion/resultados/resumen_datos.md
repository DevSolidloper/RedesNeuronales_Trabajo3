# Resumen de datos del Módulo 2 (conducción distractiva)

Generado por `modulo2_conduccion/src/describir.py`. Dataset: *Multi-Class Driver Behavior Image Dataset* (Mendeley Data, DOI 10.17632/mzb4b6dff3.1, CC BY 4.0).

## 1. Imágenes por clase y resolución

Total de imágenes: **7276**. Figura: `figures/m2_distribucion_clases.png`.

|  | imágenes |
|---|---|
| Conducción segura | 1679 |
| Giro | 1339 |
| Escribir en el teléfono | 1561 |
| Hablar por teléfono | 1513 |
| Otros | 1184 |
| Total | 7276 |

Resoluciones distintas: 32 (ancho x alto tras corregir la orientación EXIF). Las 8 más frecuentes; las otras 24 suman 24 imágenes:

| ancho | alto | orientacion | imágenes |
|---|---|---|---|
| 640 | 480 | horizontal | 6629 |
| 3072 | 4096 | vertical | 262 |
| 683 | 384 | horizontal | 183 |
| 2460 | 3280 | vertical | 136 |
| 3024 | 4032 | vertical | 32 |
| 720 | 1280 | vertical | 8 |
| 576 | 720 | vertical | 1 |
| 611 | 964 | vertical | 1 |

Resolución por clase (las 5 más frecuentes; riesgo de atajo si una clase tiene otra mezcla de resoluciones o formatos):

| clase_nombre | 2460x3280 | 3024x4032 | 3072x4096 | 640x480 | 683x384 | otras | % fuera de 640x480 |
|---|---|---|---|---|---|---|---|
| Conducción segura | 32 | 9 | 61 | 1531 | 24 | 22 | 8.8 |
| Escribir en el teléfono | 16 | 0 | 26 | 1505 | 14 | 0 | 3.6 |
| Giro | 30 | 6 | 53 | 1187 | 61 | 2 | 11.4 |
| Hablar por teléfono | 18 | 5 | 32 | 1434 | 24 | 0 | 5.2 |
| Otros | 40 | 12 | 90 | 972 | 60 | 10 | 17.9 |

Formato por clase:

| clase_nombre | JPEG | PNG |
|---|---|---|
| Conducción segura | 1644 | 35 |
| Escribir en el teléfono | 1547 | 14 |
| Giro | 1277 | 62 |
| Hablar por teléfono | 1489 | 24 |
| Otros | 1119 | 65 |

Orientación por clase:

| clase_nombre | cuadrada | horizontal | vertical |
|---|---|---|---|
| Conducción segura | 0 | 1555 | 124 |
| Escribir en el teléfono | 0 | 1519 | 42 |
| Giro | 0 | 1248 | 91 |
| Hablar por teléfono | 0 | 1458 | 55 |
| Otros | 1 | 1032 | 151 |

Formatos de archivo:

| formato | imágenes |
|---|---|
| JPEG | 7076 |
| PNG | 200 |

## 2. Cómo se construyó el conjunto según el artículo

Fuente: Afridi et al. (2025), Data in Brief, DOI 10.1016/j.dib.2025.111529 (PMC12019831, texto vía Europe PMC, licencia CC BY 4.0). Citas textuales:

> Specifications Table Subject Computer Science Specific subject area Driver Behavior Analysis, Computer Vision, Real-Time Detection, Road Safety Monitoring Type of data JPEG Data collection This data was collected in October 2024 for research purposes.

> The photos were taken in Savar, Dhaka, Bangladesh, using two separate personal cell phone cameras in both private vehicles and public buses.

> Data Description The dataset comprises 7286 high-resolution images captured in Ashulia, Dhaka, Bangladesh, under real-world driving conditions, encompassing both private vehicles and public buses.

> The study involved 178 drivers aged 20–50 years, representing a diverse demographic to ensure the dataset's generalizability across different age groups and driving experiences.

> Data collection spanned over a period of 30 days, with each driver being monitored for approximately 1–2 hours per day.

> Each image was manually annotated into one of five behavior classes, ensuring accurate labeling for training and evaluation purposes.

> Dataset statistics • Safe Driving: 1679 images • Turning: 1343 images • Talking on the Phone: 1513 images • Texting on the Phone: 1561 images • Others: 1190 images Each image has a resolution of 400 × 600 pixels, ensuring consistency for machine learning applications.

> Data augmentation techniques Online data augmentation techniques were applied during the training process to increase the dataset's variability and simulate real-world scenarios.

> These techniques included: • Random Rotation (up to 15°) • Horizontal Flipping • Brightness Adjustment • Random Cropping Augmentation was performed online to avoid introducing bias and to ensure that the dataset remains suitable for unbiased evaluation.

> Data augmentation was used to increase the variability of the dataset by simulating various real-world scenarios using techniques such as rotating, flipping, zooming, brightness adjustment, and cropping.

> Extended images were stored in the same folder as their corresponding original class to ensure that they inherited the correct labels without requiring additional manual intervention ( Fig. 1 ).

> Extended images were stored in the same folder as their corresponding original class to ensure that they inherited the correct labels without requiring additional manual intervention.

### Contraste entre el artículo y lo observado

|  | artículo (2.1 Dataset statistics) | observado en el zip | diferencia |
|---|---|---|---|
| Conducción segura | 1679 | 1679 | 0 |
| Giro | 1343 | 1339 | -4 |
| Escribir en el teléfono | 1561 | 1561 | 0 |
| Hablar por teléfono | 1513 | 1513 | 0 |
| Otros | 1190 | 1184 | -6 |
| Total | 7286 | 7276 | -10 |

Observaciones:

- Los conteos por clase del zip (7276 legibles + 10 ilegibles = 7286) coinciden con los del artículo (7286 en total): el zip contiene el conjunto declarado, no una versión ampliada con copias aumentadas. Los 10 archivos ilegibles (rellenos de ceros) se excluyeron (`data/processed/m2_inventario_excluidos.csv`).
- El artículo declara una resolución uniforme de 400x600 píxeles; en el zip la más frecuente es 640x480 (91.1 %) y hay 32 resoluciones distintas (incluidas fotos de teléfono de hasta 3072x4096). El artículo tampoco menciona imágenes PNG; hay 200.
- El artículo describe el aumento de datos de dos formas (secciones 3.3 y 3.4): aumento *online* durante el entrenamiento y aumento almacenado en las carpetas de clase ('Extended images were stored in the same folder as their corresponding original class'). Como los conteos coinciden con el total declarado de imágenes originales y no hay sha256 repetidos, no hay evidencia de copias aumentadas almacenadas en el zip; sí hay muchas imágenes casi idénticas (7161 imágenes, 98.4 %, en grupos de tamaño > 1; sección 5), coherentes con fotogramas consecutivos de las mismas sesiones.
- Inconsistencias del artículo: lugar (Savar en la tabla de especificaciones, Ashulia en la descripción) y repositorio declarado Zenodo (10.5281/zenodo.14908802) frente a Mendeley Data para el zip analizado.
- El artículo reporta 178 conductores, pero el zip no trae identificador de conductor, ángulo de cámara ni tipo de vehículo: no se puede particionar por conductor, solo por grupos de similitud.

## 3. Balance de clases

Clase mayoritaria / minoritaria = 1.42. Figuras: `figures/m2_distribucion_clases.png`, `figures/m2_distribucion_particiones.png`.

Imágenes por clase y partición (partición por grupos, 70/15/15):

|  | entrenamiento | validacion | prueba | total |
|---|---|---|---|---|
| Conducción segura | 1154 | 259 | 266 | 1679 |
| Giro | 932 | 200 | 207 | 1339 |
| Escribir en el teléfono | 1073 | 258 | 230 | 1561 |
| Hablar por teléfono | 1037 | 244 | 232 | 1513 |
| Otros | 822 | 176 | 186 | 1184 |

## 4. Iluminación, contraste, nitidez, ángulo y tipo de vehículo

Figura: `figures/m2_iluminacion.png`. Medianas por clase (brillo y contraste en escala 0-255; nitidez = varianza del laplaciano; tamaño medio de archivo en KB):

|  | n | brillo_med | brillo_iqr | contraste_med | nitidez_med | tamano_kb |
|---|---|---|---|---|---|---|
| Conducción segura | 1679 | 91.2 | 13.6 | 78.8 | 737.8 | 350.2 |
| Giro | 1339 | 92.5 | 12.1 | 77.1 | 743.6 | 392.2 |
| Escribir en el teléfono | 1561 | 91.1 | 14.1 | 79.4 | 790.4 | 176.1 |
| Hablar por teléfono | 1513 | 91.6 | 12.8 | 79.2 | 742.7 | 220.6 |
| Otros | 1184 | 95.8 | 15.8 | 78.7 | 756.8 | 656.3 |

El ángulo de cámara y el tipo de vehículo **no tienen etiquetas** en el dataset; no se pueden cuantificar. Solo se midió lo siguiente: orientación de la imagen (sección 1) y metadatos EXIF. Imágenes con EXIF de fecha original: 436 de 7276. Cámaras según EXIF:

| camara | imágenes |
|---|---|
| (sin EXIF)  | 6840 |
| motorola motorola edge 50 fusion | 404 |
| Apple iPhone 11 | 32 |

## 5. Duplicados, elección del umbral y verificación de fuga

Señales: sha256 idéntico; pHash de 64 bits (DCT 32x32 -> 8x8) con distancia de Hamming mínima entre la imagen y su espejo horizontal; similitud coseno de embeddings de resnet18 (ImageNet, congelado); y misma cámara con <= 2 s de diferencia EXIF. Los grupos son las componentes conexas del grafo de pares. Los grupos con más de 15 % del dataset van completos a entrenamiento; el resto se reparte por grupos con estratificación hasta 70/15/15. Figura de calibración con el umbral elegido: `figures/m2_pares_duplicados.png`.

Pares candidatos por señal (umbrales de exploración, `duplicados.*.umbral_exploracion`):

| senal | pares |
|---|---|
| sha256 | 0 |
| phash | 121864 |
| embedding | 284328 |
| exif | 36902 |

Comparación de combinaciones de umbrales (la partición se rehace con cada una; los pares cruzados se cuentan exhaustivamente bajo cada umbral `cruz_*`):

| pHash <= | coseno >= | grupos | mayor grupo | gigantes | imgs en gigantes | entren. | valid. | prueba | mín. por clase val/prueba | error máx. por clase (pp) | Hamming mín. entre part. | coseno máx. entre part. | factible | cruz_phash_le2 | cruz_phash_le4 | cruz_phash_le6 | cruz_coseno_ge0.93 | cruz_coseno_ge0.95 | cruz_coseno_ge0.97 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.93 | 38 | 3890 | 3 | 6617 | 0.909 | 0.046 | 0.045 | 23 | 26.41 | 8 | 0.929 | False | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0.93 | 42 | 3888 | 3 | 6612 | 0.909 | 0.045 | 0.046 | 23 | 26.41 | 6 | 0.929 | False | 0 | 0 | 9 | 0 | 0 | 0 |
| 6 | 0.95 | 104 | 3723 | 3 | 6379 | 0.877 | 0.06 | 0.063 | 37 | 23.53 | 8 | 0.95 | False | 0 | 0 | 0 | 850 | 0 | 0 |
| 4 | 0.95 | 172 | 3015 | 2 | 4413 | 0.69 | 0.156 | 0.154 | 176 | 1.53 | 6 | 0.95 | True | 0 | 0 | 284 | 1671 | 0 | 0 |
| 2 | 0.97 | 1200 | 329 | 0 | 0 | 0.7 | 0.15 | 0.15 | 178 | 0.07 | 4 | 0.97 | True | 0 | 1676 | 13019 | 70203 | 6177 | 0 |

Criterios de factibilidad: validación y prueba >= 12 % del dataset cada una; cada clase con >= 100 imágenes en validación y en prueba; error por clase y partición <= 3.0 puntos porcentuales. Se eligió la primera combinación factible del orden de `particion.candidatos` (de mayor a menor protección: agrupa más pares): **pHash <= 4, coseno >= 0.95**. Las combinaciones no factibles producen un grupo gigante de 3723 a 3890 imágenes que, al ir a entrenamiento, deja a validación y prueba por debajo de lo exigido. Consecuencia de la elección: el mayor grupo va completo a entrenamiento, así que entrenamiento contiene una agrupación grande de escenas parecidas y validación/prueba se toman de las demás sesiones.

Grupos con los umbrales elegidos: 172 en total, 57 con más de una imagen; 7161 imágenes pertenecen a grupos de tamaño > 1; grupos que mezclan clases: 17. Distribución del tamaño de grupo:

| tamaño del grupo | grupos |
|---|---|
| 1 | 115 |
| 2 | 21 |
| 3-5 | 10 |
| 6-10 | 3 |
| 11-25 | 5 |
| 26-50 | 5 |
| 51-100 | 3 |
| >100 | 10 |

Verificación de fuga (`figures/m2_verificacion_fuga.png`). Pares no ordenados que cruzan particiones y superan el umbral:

|  | partición por grupo | partición aleatoria por imagen (80/10/10) |
|---|---|---|
| pHash <= 4 (con espejo) | 0 | 17940 |
| Embedding coseno >= 0.95 | 0 | 32683 |
| sha256 idéntico | 0 | 0 |
| EXIF misma ráfaga | 0 | 13506 |
| Imágenes de val/prueba con vecino en entrenamiento (pHash) | 0 | 1225 |
| Imágenes de val/prueba con vecino en entrenamiento (embedding) | 0 | 1386 |

Entre cualquier par de particiones distintas, la distancia de Hamming mínima con la partición por grupo es 6 y el coseno máximo 0.950; con la aleatoria, 0 y 0.998. Desde validación/prueba hacia entrenamiento: Hamming mínima 6 y la similitud coseno máxima es 0.950; con la partición aleatoria son 0 y 0.998. La diferencia cuantifica la fuga que tendría un split ingenuo: las métricas de prueba quedarían infladas porque el modelo vería copias casi idénticas.

## 6. Hipótesis sobre la dificultad de separar las clases

Como indicio descriptivo (sin entrenar nada) se calculó, con embeddings ImageNet congelados, la proporción de vecinos más cercanos (excluyendo casi duplicados: pHash <= 2, coseno >= 0.97) por clase (filas: clase real; columnas: clase del vecino) y la similitud coseno entre centroides de clase (embeddings centrados):

|  | Conducción segura | Giro | Escribir en el teléfono | Hablar por teléfono | Otros |
|---|---|---|---|---|---|
| Conducción segura | 0.576 | 0.027 | 0.168 | 0.094 | 0.135 |
| Giro | 0.034 | 0.82 | 0.031 | 0.012 | 0.103 |
| Escribir en el teléfono | 0.129 | 0.03 | 0.532 | 0.164 | 0.145 |
| Hablar por teléfono | 0.067 | 0.017 | 0.177 | 0.492 | 0.248 |
| Otros | 0.127 | 0.058 | 0.095 | 0.075 | 0.644 |

|  | Conducción segura | Giro | Escribir en el teléfono | Hablar por teléfono | Otros |
|---|---|---|---|---|---|
| Conducción segura | 1 | -0.476 | -0.19 | -0.303 | -0.178 |
| Giro | -0.476 | 1 | -0.363 | -0.342 | 0.102 |
| Escribir en el teléfono | -0.19 | -0.363 | 1 | -0.12 | -0.322 |
| Hablar por teléfono | -0.303 | -0.342 | -0.12 | 1 | -0.214 |
| Otros | -0.178 | 0.102 | -0.322 | -0.214 | 1 |

Hipótesis a contrastar con los modelos (no son resultados). El vecino más cercano refleja también conductor y escena, no solo la conducta.

1. **Clase más fácil y más difícil.** Por proporción de vecinos de su misma clase, la más separable es Giro (82.0 %) y la menos separable es Hablar por teléfono (49.2 %). Hipótesis: las clases con baja proporción serán las de menor sensibilidad en los modelos.
2. **Confusiones esperadas** (clase real: mayores confusiones según el vecino más cercano y motivo hipotético):
   - Hablar por teléfono (49.2 % de su clase): Otros (24.8 %), Escribir en el teléfono (17.7 %). Hipótesis para el par principal: 'otros' incluye gestos con la mano cerca de la cara (beber, comer, rascarse) que se parecen a llevar el teléfono al oído.
   - Escribir en el teléfono (53.2 % de su clase): Hablar por teléfono (16.4 %), Otros (14.5 %). Hipótesis para el par principal: en ambas el teléfono es un objeto pequeño en la mano; a baja resolución solo cambia su posición (al oído o frente al cuerpo).
   - Conducción segura (57.6 % de su clase): Escribir en el teléfono (16.8 %), Otros (13.5 %). Hipótesis para el par principal: al mirar el teléfono en el regazo la postura y la mirada son casi las de conducir; solo cambia la mano o el teléfono.
   - Otros (64.4 % de su clase): Conducción segura (12.7 %), Escribir en el teléfono (9.5 %). Hipótesis para el par principal: 'otros' es heterogénea y muchas de sus imágenes difieren poco de conducir con normalidad.
   - Giro (82.0 % de su clase): Otros (10.3 %), Conducción segura (3.4 %). Hipótesis para el par principal: ambas pueden mostrar al conductor mirando hacia un lado.
3. **Atajos técnicos.** La clase con mayor proporción de imágenes fuera de 640x480 es Otros (17.9 %, frente a 8.9 % del total), con 5.5 % en PNG (total 2.7 %) y brillo mediano 95.8 (total 92.2). Hipótesis: un clasificador podría explotar la resolución, el formato o el brillo; se mitiga reescalando todo a un tamaño fijo y se mide con una regresión logística solo con metadatos.
4. **Escena y sesión.** El 98.4 % de las imágenes tiene alguna casi duplicada (grupos de tamaño > 1), el mayor grupo tiene 3015 imágenes (41.4 %) y 17 grupos mezclan clases (mismo conductor y escena con conductas distintas). Hipótesis: gran parte de la señal visual es conductor y escena; una partición por imagen inflaría las métricas (con ella habría 17940 pares pHash cruzando particiones) y una partición por grupos dará métricas más bajas y más honestas.
5. **Generalización.** Todo viene de un solo lugar (Dhaka) y de pocos teléfonos según el artículo; no se espera generalizar a otras cámaras, vehículos ni países sin datos adicionales.
