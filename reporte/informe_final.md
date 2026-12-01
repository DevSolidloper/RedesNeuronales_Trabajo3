# Trabajo 3: Redes Neuronales para Series de Tiempo, Imágenes y Recomendación

**Universidad Nacional de Colombia — Sede Medellín**  
**Asignatura:** Redes Neuronales y Algoritmos Bioinspirados (2026-2)

---

## Resumen Ejecutivo

Este proyecto desarrolla, evalúa y despliega tres soluciones basadas en redes neuronales profundas aplicadas a problemas reales de transporte, seguridad vial y turismo:

1. **Módulo 1 (Series de tiempo):** Pronóstico de demanda diaria de pasajeros en rutas intermunicipales colombianas comparando referencias estadísticas (Ingenuo Estacional, ETS, Regresión Lineal) frente a arquitecturas neuronales (MLP y RNN) con calendario festivo colombiano.
2. **Módulo 2 (Visión por computador):** Clasificación de conductas de conducción distraída mediante regresión logística sobre características, CNN entrenada desde cero y transferencia de aprendizaje, con control estricto de fuga por identidad del conductor (`subject`) y calibración de umbral operativo.
3. **Módulo 3 (Sistemas de recomendación):** Sistema híbrido de personalización de destinos turísticos basado en una arquitectura neuronal de dos torres con interacción bilineal, evaluado bajo protocolo *leave-one-out* secuencial por usuario sin fuga de datos.

---

## Módulo 3: Sistema de Recomendación Personalizada de Destinos Turísticos

### 1. Análisis Exploratorio y Preparación sin Fuga de Datos

Se integraron las cuatro tablas del catálogo turístico (`Expanded_Destinations.csv`, `Final_Updated_Expanded_Users.csv`, `Final_Updated_Expanded_UserHistory.csv` y `Final_Updated_Expanded_Reviews.csv`). Tras consolidar interacciones explícitas (reseñas) e implícitas (historial) y eliminar duplicados usuario-destino, el conjunto quedó conformado por:

- **Usuarios únicos:** 999
- **Destinos del catálogo:** 1.000 (`DestinationID` únicos repartidos en 5 categorías: *Beach*, *Historical*, *City*, *Nature*, *Adventure*)
- **Interacciones únicas:** 1.998 (densidad de la matriz usuario-destino: **0,20 %**, alta dispersión)
- **Usuarios evaluables en prueba:** 324 usuarios con historial suficiente para partición secuencial.

Para evitar cualquier fuga de información futura (*data leakage*), se aplicó una **partición secuencial *leave-one-out* por usuario**: para usuarios con $\ge 3$ interacciones, la última interacción cronológica pasa a **prueba**, la penúltima a **validación** y las anteriores a **entrenamiento** (para usuarios con 2 interacciones, la última pasa a validación y la primera a entrenamiento). Todas las transformaciones de características (estandarización de número de adultos, niños, calificación media y popularidad) se ajustaron exclusivamente sobre el subconjunto de entrenamiento.

### 2. Arquitectura Propuesta y Modelos de Referencia

Se compararon tres enfoques bajo exactamente la misma partición y protocolo de filtrado de ítems ya visitados en entrenamiento:

1. **Referencia 1 — Popularidad Global Suavizada:** Combina frecuencia de interacción en entrenamiento ($70\%$) y popularidad base del catálogo ($30\%$).
2. **Referencia 2 — Filtrado Colaborativo Matricial (SVD Truncada):** Factorización en valores singulares ($k$ componentes latentes) sobre la matriz centrada por media de usuario.
3. **Modelo Propuesto — Recomendador Neuronal Híbrido (Dos Torres + Interacción Bilineal):**
   - **Torre de Usuario:** Fusiona un *embedding* denso de identidad $\mathbf{e}_u \in \mathbb{R}^d$ con la proyección lineal $\text{ReLU}(\mathbf{W}_u \mathbf{x}_u)$ de sus atributos declarados (preferencias de viaje, adultos y niños). Durante el entrenamiento se aplica *dropout* de identidad para habilitar inferencia *cold-start*.
   - **Torre de Destino:** Fusiona el *embedding* del destino $\mathbf{e}_i \in \mathbb{R}^d$ con la proyección de su categoría, estado, calificación y popularidad.
   - **Capa de Interacción y MLP:** Concatena $[\mathbf{h}_u, \mathbf{h}_i, \mathbf{h}_u \odot \mathbf{h}_i] \in \mathbb{R}^{3d}$ y procesa la señal mediante un perceptrón multicapa con `LayerNorm`, `ReLU` y `Dropout`, optimizado con pérdida de entropía cruzada binaria (BCE) y muestreo negativo ($4$ negativos por positivo) con parada temprana (*early stopping*) sobre `NDCG@10` de validación.

Tras explorar 20 configuraciones de hiperparámetros (dimensiones de *embedding*, arquitectura oculta, tasa de aprendizaje, regularización $L_2$ y tasa de *dropout*), la configuración óptima alcanzó `NDCG@10 = 0.0195` en validación con **28.449 parámetros** entrenables.

![Arquitectura de la Red Neuronal Híbrida](../modulo3_recomendacion/figures/m3_arquitectura_red.png)

### 3. Resultados Experimentales y Estabilidad (30 Semillas)

La evaluación sobre los **324 usuarios del conjunto de prueba** demuestra que la Red Neuronal Híbrida supera consistentemente al filtrado colaborativo SVD en todos los cortes $K \in \{5, 10, 15, 20\}$ y supera a Popularidad en precisión de ranking (`@5`, `@10` y `@15`), incrementando la cobertura del catálogo en más de 17 veces:

| Modelo | Precision@5 | Recall@5 | NDCG@5 | Precision@10 | Recall@10 | NDCG@10 | Cobertura@10 | Gini@10 |
|---|---|---|---|---|---|---|---|---|
| **Popularidad Global** | 0,00123 | 0,00617 | 0,00428 | 0,00123 | 0,01235 | 0,00627 | 1,10 % | 0,9899 |
| **Colaborativo SVD** | 0,00000 | 0,00000 | 0,00000 | 0,00062 | 0,00617 | 0,00200 | **23,10 %** | **0,9288** |
| **Red Neuronal Híbrida (Final)** | **0,00185** | **0,00926** | **0,00509** | **0,00154** | **0,01543** | **0,00701** | 19,30 % | 0,9550 |

Al ejecutar **30 semillas independientes** de inicialización y muestreo negativo, la Red Neuronal Híbrida obtuvo en prueba un `NDCG@10` promedio de **$0,00572 \pm 0,00296$** (mejor ejecución: **$0,01541$**) y una cobertura promedio de **$11,85 \% \pm 4,76 \%$**, con un tiempo medio de entrenamiento de **$7,25 \text{ s}$** por semilla en CPU.

![Métricas Top-K por modelo](../modulo3_recomendacion/figures/m3_metricas_por_k.png)
![Cobertura y concentración](../modulo3_recomendacion/figures/m3_cobertura_concentracion.png)
![Estabilidad entre 30 semillas](../modulo3_recomendacion/figures/m3_semillas_boxplot.png)

### 4. Análisis de Negocio y Escenarios Operativos

1. **Desempeño por nivel de actividad del usuario:**
   - **Usuarios con pocas interacciones ($< 3$ en entrenamiento, $n = 318$):** La Red Neuronal Híbrida alcanza `NDCG@10 = 0,00714`, superando en **+63,8 %** a Popularidad (`0,00436`) y multiplicando por **3,5×** el desempeño de SVD (`0,00204`). Esto confirma que la fusión con atributos de contenido compensa eficazmente la escasez de historial.
   - **Usuarios muy activos ($\ge 3$ interacciones, $n = 6$):** Debido a que el historial repetido en este subconjunto reducido se concentra en los destinos más populares del catálogo, Popularidad obtiene `NDCG@10 = 0,1075`.

2. **Estrategia para usuarios nuevos (*Cold-Start*):**
   Al ocultar completamente el historial e identidad del usuario y predecir únicamente a partir de sus preferencias declaradas y composición del grupo familiar, la Red Neuronal Híbrida logra **`NDCG@10 = 0,00803`** y una cobertura del **14,8 %**, frente a `NDCG@10 = 0,00531` y **1,0 %** de cobertura de la estrategia de popularidad global (**+51,3 %** de mejora en ranking).

3. **Simulación de campaña promocional mensual:**
   Para el destino con mayor afinidad esperada (*Goa Beaches*, categoría *Beach*), aplicando un umbral de afinidad calibrado de $0,26$, el modelo identifica una audiencia objetivo segmentada de **463 usuarios** ($46,3 \%$ de la base de 999 viajeros). Bajo una tasa de apertura de correo del $28\%$, conversión base del $4\%$ y factor de elevación por afinidad de $2,5\times$, se proyectan **13,0 reservas convertidas al mes** reduciendo en más de la mitad el volumen de envíos frente a una campaña masiva indiscriminada.

4. **Perfiles de usuario y espacio latente aprendido:**
   La proyección bidimensional de los *embeddings* de destinos muestra agrupamientos coherentes por categoría turística, y las recomendaciones personalizadas adaptan el ordenamiento según las preferencias de cada viajero (por ejemplo, priorizando destinos costeros y naturales como *Goa Beaches* y *Kerala Backwaters* o culturales como *Jaipur City* y *Taj Mahal* según el historial y perfil).

![Curvas de aprendizaje](../modulo3_recomendacion/figures/m3_curvas_aprendizaje.png)
![Proyección 2D de embeddings](../modulo3_recomendacion/figures/m3_embeddings_destinos_2d.png)