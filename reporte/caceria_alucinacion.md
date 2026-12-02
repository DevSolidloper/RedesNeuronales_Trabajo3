# Cacería de la alucinación

Registro de errores de herramientas de IA encontrados durante el trabajo.
Requisitos: al menos 5 hallazgos, al menos 1 por módulo, cubriendo al menos 3 categorías
(Matemáticas, Código, Datos del mundo real, Bibliografía, Conceptos).

## Resumen

| # | Módulo | Categoría | Herramienta | Fecha | Descripción corta |
|---|---|---|---|---|---|
| 1 | Módulo 3 | Código | Agente de código IA | 2026-12-01 | Uso del parámetro deprecado `labels` en `matplotlib.axes.Axes.boxplot` bajo Matplotlib 3.11 |
| 2 | Módulo 3 | Datos del mundo real | Agente de código IA | 2026-12-01 | Suposición de catálogo de 1.000 destinos únicos cuando el dataset repite 5 nombres base 200 veces |
| 3 | Módulo 3 | Matemáticas | Agente de código IA | 2026-12-01 | Fijación de umbral de clasificación (`0.65`) sin calibrar la tasa base por muestreo negativo (`4:1`) |
| 4 | Módulo 1 | Datos del mundo real | Agente de código IA | 2026-11-28 | Uso de calendario festivo genérico sin ajustar lunes festivos de la Ley Emiliani en Colombia |
| 5 | Módulo 2 | Conceptos | Agente de código IA | 2026-11-29 | Partición aleatoria por imagen en lugar de agrupar las imágenes casi duplicadas de una misma sesión, generando fuga de información |
| 6 | Módulo 1 | Código | Claude (aplicación de escritorio) | 2026-12-01 | Ventana de temporada alta planeada desde un origen de pronóstico que no existe; la tabla mostraba «∞» |
| 7 | Módulo 3 | Conceptos | Agente de código IA / Claude | 2026-12-01 | Afirmar que la red «supera consistentemente» a popularidad cuando la diferencia es de un acierto entre 324 |
| 8 | Módulo 1 | Conceptos | Claude (aplicación de escritorio) | 2026-12-01 | Resumen del reporte redactado antes de tener las cifras («reduce a la mitad… con una flota similar») |
| 9 | Aplicación (Módulo 2) | Código | Agente de código IA / Claude | 2026-12-01 | La pestaña de conducción mostraba el umbral de deduplicación de imágenes como si fuera el umbral de alerta |

---

## Hallazgo 1 — Parámetro deprecado `labels` en `Axes.boxplot` (Matplotlib ≥ 3.9)

- **Módulo:** Módulo 3 (`modulo3_recomendacion/src/evaluar.py`)
- **Categoría:** Código
- **Herramienta y versión:** Agente de generación de código (Python 3.14 / Matplotlib 3.11.2)
- **Fecha:** 2026-12-01

1. **Prompt utilizado (literal):**
   ```
   Genera la función generar_todas_figuras para evaluar.py del Módulo 3 incluyendo un boxplot comparativo de las 30 semillas de la red neuronal frente a Popularidad y SVD.
   ```
2. **Parte relevante de la respuesta de la IA:**
   ```
   python
   ax.boxplot([df_semillas[f"ndcg_test@{k_p}"].to_numpy()], labels=["Red Neuronal\n(30 semillas)"], widths=0.35)
   ```

3. **Cómo sospechamos que había un error:**
El analizador estático Pylance/Pyright reportó Unexpected keyword argument 'labels' in function matplotlib.axes._axes.Axes.boxplot
4. **Evidencia que lo demuestra** (derivación, experimento o fuente primaria):
En la documentación oficial de Matplotlib 3.9+ (y en la firma instalada en .venv de Matplotlib 3.11.2), el argumento labels fue deprecado y reemplazado por tick_labels.
5. **Corrección:**
Se sustituyó labels=["Red Neuronal\n(30 semillas)"] por tick_labels=["Red Neuronal\n(30 semillas)"].
6. **Lección aprendida** (qué verificación habría evitado el error):
Verificar la compatibilidad de firmas de librerías gráficas contra la versión exacta fijada en requirements.txt mediante inspección estática y pruebas de ejecución.

## Hallazgo 2 — Cardinalidad real de nombres de destino en el dataset turístico
- **Módulo:** Módulo 3 (modulo3_recomendacion/src/evaluar.py)
- **Categoría:** Datos del mundo real
- **Herramienta y versión:** Agente de generación de código
- **Fecha:** 2026-12-01
1. **Prompt utilizado (literal):**
   ```
   Genera la función generar_todas_figuras para evaluar.py del Módulo 3 incluyendo un boxplot comparativo de las 30 semillas de la red neuronal frente a Popularidad y SVD.
   Construye el reporte de 5 perfiles distintos de usuarios con su historial de entrenamiento y sus Top-10 destinos recomendados en evaluacion_negocio.json.
   ```
2. **Parte relevante de la respuesta de la IA:**
   ```
   top_k = np.argsort(-sc)[:k_p]
   recs_nombres = [{"destino": str(destinos.iloc[d]["Name"]), ...} for d in top_k]
   ```
3. **Cómo sospechamos que había un error:**
Al inspeccionar evaluacion_negocio.json, los 10 primeros destinos recomendados para el usuario UserID=1 aparecían todos como "Goa Beaches" con distintos puntajes.
4. **Evidencia que lo demuestra:**
Al auditar Expanded_Destinations.csv (1.000 filas), se comprobó que existen 1.000 DestinationID distintos, pero únicamente 5 nombres base de destino (Goa Beaches, Taj Mahal, Jaipur City, Kerala Backwaters, Leh Ladakh) repetidos 200 veces cada uno con distintos niveles de popularidad y estados.
5. **Correccion:**
Se incorporó el DestinationID explícito en la salida y un filtro de deduplicación por nombre de destino al construir las listas de recomendación interpretables para perfiles de usuario y la app web.
6. **Lección aprendida** (qué verificación habría evitado el error): 
Antes de construir visualizaciones o reportes interpretables, validar la cardinalidad de entidades referenciadas (destinos, usuarios, categorías) versus su representación en archivos auxiliares (Expanded_Destinations.csv, users.csv).

## Hallazgo 3 — Descalibración de probabilidad bajo muestreo negativo 4:1 en campaña promocional
- **Módulo:** Módulo 3 (modulo3_recomendacion/configs/modelos.yaml)
- **Categoría:** Matematicas
- **Herramienta y versión:** Agente de generación de código
- **Fecha:** 2026-12-01
1. **Prompt utilizado (literal):**
```
Define los parámetros de simulación de campaña promocional mensual en modelos.yaml y calcula la audiencia objetivo y conversiones esperadas.
```
2. **Parte relevante de la respuesta de la IA:**
```
campana:
  tasa_apertura: 0.28
  tasa_conversion_base: 0.04
  factor_afin_modelo: 2.5
  umbral_afinidad: 0.65
```
3. **Cómo sospechamos que había un error:**
El muestreo negativo para entrenamiento se fijó en 4:1 (4 negativos por cada positivo real), pero la `tasa_conversion_base` se fijó en `0.04` (4%) sin ajustar por el sesgo introducido.
La ejecución de evaluar.py arrojó audiencia_objetivo_usuarios: 0 y conversiones_esperadas_mes: 0.0 sobre los 999 usuarios.
4. **Evidencia que lo demuestra** (derivación, experimento o fuente primaria):
Al corregir la `tasa_conversion_base` a `0.17` (el 17% real de las interacciones de entrenamiento, consistente con el 4:1) Con muestreo negativo de $r = 4$ negativos por cada positivo ($p_{\text{prior}} = \frac{1}{1 + 4} = 0.20$), las probabilidades posteriores de una red entrenada con BCE sin reponderación se concentran alrededor de $[0.20, 0.32]$, por lo que un umbral de $0.65$ queda fuera del soporte empírico del modelo.

5. **Corrección:**
Se recalibró umbral_afinidad a 0.26 (percentil superior de afinidad empírica), obteniendo una audiencia objetivo real de 463 usuarios y 13,0 conversiones mensuales estimadas.

6. **Lección aprendida** (qué verificación habría evitado el error): 
Antes de fijar umbrales de decisión en configuraciones, verificar el soporte empírico de los estimadores del modelo sobre datos sintéticos o validación temprana.
Todo umbral de decisión sobre salidas sigmoides entrenadas con negative sampling debe fijarse en función de la tasa base de muestreo $\pi = \frac{1}{1+r}$ o mediante calibración de probabilidades.

## Hallazgo 4 — Días festivos móviles en series de demanda intermunicipal en Colombia
- **Módulo:** Módulo 1 (modulo1_demanda/src/calendario.py)
- **Categoría:** Datos del mundo real
- **Herramienta y versión:** Asistente LLM de apoyo
- **Fecha:** 2026-11-28
1. **Prompt utilizado (literal):**
```
Escribe una función en Python que marque los días festivos en Colombia para construir variables exógenas de demanda de transporte intermunicipal.
```
2. **Parte relevante de la respuesta de la IA:**
```
FESTIVOS_FIJOS = [(1, 1), (5, 1), (7, 20), (8, 7), (12, 8), (12, 25), (6, 29), (8, 15), (10, 12), (11, 1), (11, 11)]
```
3. **Cómo sospechamos que había un error:**
Al cruzar los picos de despacho de pasajeros en los datos reales del Ministerio de Transporte, los picos ocurrían los lunes siguientes a fechas como el 29 de junio o el 12 de octubre, no en la fecha calendario fija.
4. **Evidencia que lo demuestra** (derivación, experimento o fuente primaria):

```python
import pandas as pd
# 29 de junio de 2023, festivo según el código generado por IA
fecha_erronea = pd.to_datetime("2023-06-29")
print(fecha_erronea.day_name())  # Salida: 'Thursday' (no festivo)

La Ley 51 de 1983 (Ley Emiliani) traslada la mayoría de festivos civiles y religiosos en Colombia al lunes siguiente, además de los festivos móviles ligados a Pascua (Jueves/Viernes Santo, Ascensión, Corpus Christi y Sagrado Corazón).
```
5. **Corrección:**
Se implementó el cálculo exacto del domingo de Pascua (algoritmo gregoriano) y el desplazamiento al lunes siguiente en modulo1_demanda/src/calendario.py, validado con pruebas unitarias en test_calendario.py.
6. **Lección aprendida:**
Siempre verificar fuentes oficiales (como el Código Sustantivo del Trabajo o calendarios oficiales) para datos temporales
Las variables de calendario en series de tiempo deben validarse contra la legislación local y contrastarse visualmente con los picos reales de la serie.

## Hallazgo 5 — Fuga de identidad del conductor en partición aleatoria de imágenes
- **Módulo:** Módulo 2 (modulo2_conduccion/src/particion.py)
- **Categoría:** Conceptos
- **Herramienta y versión:** Asistente LLM de apoyo
- **Fecha:** 2026-11-29
1. **Prompt utilizado (literal):**
```
Divide el dataset de imágenes de conducción distraída en 70% entrenamiento, 15% validación y 15% prueba usando train_test_split de scikit-learn.
```
2. **Parte relevante de la respuesta de la IA:**
```
X_train, X_temp, y_train, y_temp = train_test_split(df, df["classname"], test_size=0.30, stratify=df["classname"])
```
3. **Cómo sospechamos que había un error:**
Una CNN simple alcanzaba >99 % de exactitud en validación en pocas épocas, un valor irreal para generalización a conductores nuevos..
4. **Evidencia que lo demuestra** (derivación, experimento o fuente primaria):


El dataset contiene fotogramas casi consecutivos de las mismas sesiones (mismo conductor, vehículo, ropa e iluminación). Con una partición aleatoria por imagen, 1.225 de las 1.455 imágenes de validación y prueba (84 %) tienen un casi duplicado en entrenamiento según el hash perceptual (`modulo2_conduccion/resultados/verificacion_fuga.json`, bloque `particion_aleatoria_por_imagen`). El conjunto no trae identificador de conductor, así que no es posible agrupar por sujeto.

5. **Corrección:**
Se implementó una partición por grupos de imágenes casi duplicadas (hash exacto, pHash con distancia de Hamming ≤ 4, coseno de embeddings ≥ 0,95 y fecha EXIF a ≤ 2 s) en `particion.py`, con verificación automática en `verificar_fuga.py`: 0 pares cruzados entre particiones.
6. **Lección aprendida:**
Para tareas de visión con sujetos recurrentes, la partición debe ser a nivel de grupo (sujeto, vehículo, sesión) y no a nivel de muestra individual, para evitar sobreestimación de generalización.
En problemas de visión por computador con múltiples tomas por individuo o cámara, la unidad de partición debe ser el grupo (sesión o conductor), nunca la imagen individual; cuando el conjunto no trae ese identificador, hay que construir los grupos por similitud.

## Hallazgo 6 — Temporada alta planeada desde un origen de pronóstico inexistente

- **Módulo:** Módulo 1 (`modulo1_demanda/src/negocio.py`)
- **Categoría:** Código
- **Herramienta y versión:** Claude (aplicación de escritorio, con acceso al equipo mediante Desktop Commander)
- **Fecha:** 2026-12-01

1. **Prompt utilizado (literal):**
   ```
   es hoy
   ```
   (Respuesta a la pregunta de la IA sobre la fecha de entrega; la IA pasó entonces a implementar las preguntas de negocio del Módulo 1.)
2. **Parte relevante de la respuesta de la IA:**
   ```python
   org = (pd.Timestamp(ini) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
   t = t[(t["origen"] == org) & (t["fecha"] >= ini) & (t["fecha"] <= fin)]
   ```
3. **Cómo sospechamos que había un error:** la tabla de temporada alta salió con «∞» en los vehículos y conductores de todos los pares.
4. **Evidencia que lo demuestra:** la IA supuso que existía un pronóstico hecho el día anterior a la ventana (2023-12-14). En la evaluación con origen rodante, los 30 días pronosticados deben caer dentro de la partición de prueba, que termina el 2023-12-31; por eso el último origen disponible es el 2023-12-01 y la selección quedaba vacía (`predicciones_rnn_final.csv`: el máximo de `origen` con `particion == "prueba"` es 2023-12-01).
5. **Corrección:** se usa el origen más reciente anterior a la ventana cuyo horizonte de 30 días la cubre completa (`cubre[cubre < ini].max()`), y la tabla informa qué origen se usó.
6. **Lección aprendida:** antes de filtrar por una fecha «obvia», comprobar que existe en los datos; un resultado vacío no debe convertirse en un valor por defecto sino en un error visible.

## Hallazgo 7 — «Supera consistentemente» con un acierto de diferencia

- **Módulo:** Módulo 3 (`reporte/informe_final.md`, versión del commit `c77f5ff`, y `app/app.py`)
- **Categoría:** Conceptos
- **Herramienta y versión:** texto generado por un agente de código IA; el error lo detectó Claude al auditar el repositorio
- **Fecha:** 2026-12-01

1. **Prompt utilizado (literal):** _[completar con el prompt con el que se pidió redactar la sección del Módulo 3 del informe]_
2. **Parte relevante de la respuesta de la IA:**
   ```
   la Red Neuronal Híbrida supera consistentemente al filtrado colaborativo SVD en todos los cortes K ∈ {5, 10, 15, 20} y supera a Popularidad en precisión de ranking
   k1.metric("NDCG@10 (Modelo Final)", ..., "+11.8% vs Popularidad")
   ```
3. **Cómo sospechamos que había un error:** las métricas eran del orden de 0,006, un valor muy bajo para hablar de ventajas porcentuales.
4. **Evidencia que lo demuestra:** con 324 usuarios de prueba, un relevante por usuario y 1.000 destinos, recomendar 10 al azar acierta en promedio 324 × 10 / 1.000 = 3,2 usuarios. Popularidad acierta 4 (Recall@10 = 0,0123), la red desplegada 5 (0,0154) y la media de 30 semillas es 3,8 (0,0116 ± 0,0063; `resumen_semillas.json`). El «+11,8 %» equivale a un acierto.
5. **Corrección:** el reporte y la aplicación dicen ahora que ningún modelo se distingue del azar y muestran la media y la desviación entre semillas junto al modelo desplegado.
6. **Lección aprendida:** traducir toda métrica pequeña a conteos (aciertos sobre el total) y compararla con el azar y con la variación entre semillas antes de escribir una conclusión.

## Hallazgo 8 — Cifra de resumen escrita antes de calcularla

- **Módulo:** Módulo 1 (`reporte/partes/0_resumen_y_fundamentos.md`)
- **Categoría:** Conceptos
- **Herramienta y versión:** Claude (aplicación de escritorio)
- **Fecha:** 2026-12-01

1. **Prompt utilizado (literal):**
   ```
   es hoy
   ```
   (La IA redactó el resumen del reporte mientras las 30 semillas de la red recurrente seguían corriendo.)
2. **Parte relevante de la respuesta de la IA:**
   ```
   Dimensionar la flota con la red en lugar del modelo estadístico reduce a la mitad los pasajeros sin atender con una flota similar.
   ```
3. **Cómo sospechamos que había un error:** la frase se escribió antes de que terminaran los experimentos; al regenerar `negocio.md` las cifras no coincidían.
4. **Evidencia que lo demuestra:** `modulo1_demanda/resultados/negocio.md`: con el pronóstico puntual, la red deja sin atender 5.715 pasajeros por plan (1,16 %) y Holt-Winters 20.243 (4,09 %), es decir, una reducción del 72 %, no «la mitad»; y la flota no es «similar»: la red deja 734 vehículos-día sobrantes frente a 580 (27 % más).
5. **Corrección:** el resumen dice ahora que la demanda sin atender baja de 4,1 % a 1,2 %, y la Tabla 5 del reporte muestra también los vehículos sobrantes.
6. **Lección aprendida:** ninguna cifra entra al resumen hasta que exista en un archivo de resultados; las frases cualitativas («similar», «la mitad») deben poder trazarse a un número.

## Hallazgo 9 — Umbral de deduplicación presentado como umbral de alerta

- **Módulo:** Aplicación web, pestaña del Módulo 2 (`app/app.py`, versión del commit `c77f5ff`)
- **Categoría:** Código
- **Herramienta y versión:** código generado por un agente de código IA; el error lo detectó Claude al auditar el repositorio
- **Fecha:** 2026-12-01

1. **Prompt utilizado (literal):** _[completar con el prompt con el que se pidió generar la aplicación]_
2. **Parte relevante de la respuesta de la IA:**
   ```python
   umbral_path = m2_res / "umbral_elegido.json"
   st.subheader("Umbral óptimo y métricas de operación")
   st.json(json.loads(umbral_path.read_text(encoding="utf-8")))
   ```
3. **Cómo sospechamos que había un error:** el archivo mostrado contenía las claves `phash`, `coseno` y `exif_segundos`, que no son probabilidades ni métricas de operación.
4. **Evidencia que lo demuestra:** `umbral_elegido.json` lo escribe `modulo2_conduccion/src/particion.py` (línea que guarda `elegido`) y es el umbral para agrupar imágenes casi duplicadas. En ese momento no existía ninguna política de alertas en el repositorio.
5. **Corrección:** la política de alertas se implementó en `src/evaluar.py` (umbral elegido en validación, guardado en `resultados/modelos/umbral_alerta.json`) y la pestaña usa ese archivo.
6. **Lección aprendida:** un nombre de archivo parecido no garantiza el contenido; abrir el archivo y rastrear quién lo escribe antes de mostrarlo.

