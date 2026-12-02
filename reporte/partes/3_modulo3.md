## 5. Módulo 3: recomendación de destinos de viaje

### 5.1 Caso de uso

La recomendación se muestra en la aplicación o el sitio web de la empresa cuando el cliente consulta la nueva línea de turismo, y en campañas de correo. Se muestran $K=5$ destinos (evaluamos hasta $K=20$). En ese momento se conocen el historial del cliente, si existe, y los datos de su perfil: preferencias declaradas, género y composición del grupo de viaje.

### 5.2 Datos

Usamos el *Travel Recommendation Dataset* (Mehra, s. f.). Tras unir reseñas e historial de visitas y eliminar pares usuario–destino repetidos quedan 999 usuarios, 1.000 destinos y 1.998 interacciones, con calificaciones de 1 a 5. La densidad de la matriz usuario–destino es 0,20 %. De los usuarios hay preferencias, género y número de adultos y niños; de los destinos, tipo, estado, popularidad y mejor época para visitar.

**Los datos son sintéticos**, y esto condiciona todo lo que sigue. La evidencia es directa: los correos son de plantilla (`@example.com`), los nombres se repiten, las reseñas son frases cortas repetidas, los 1.000 destinos corresponden a solo **5 nombres distintos** repetidos 200 veces cada uno y hay únicamente 3 combinaciones de preferencias. La distribución de interacciones es casi uniforme en lugar de seguir una cola larga pronunciada (Figura 26): el 10 % de destinos más populares concentra apenas el 20,8 % de las interacciones. El 94 % de los usuarios tiene menos de 5 interacciones y 252 tienen una sola.

![Figura 26](../modulo3_recomendacion/figures/m3_cola_larga_interacciones.png)
*Figura 26. Distribución de interacciones por destino y por usuario. Fuente: elaboración propia a partir de Mehra (s. f.).*

**Hipótesis.** Esperábamos que las preferencias declaradas explicaran el tipo de destino visitado (quien prefiere playas visita destinos de playa). No encontramos evidencia de ello: los modelos que usan esas variables no superan al azar (Sección 5.5).

### 5.3 Partición

Usamos *leave-one-out* por usuario sobre las interacciones relevantes (calificación mayor o igual que 3): para usuarios con tres o más, la última va a prueba, la penúltima a validación y el resto a entrenamiento; con dos, la segunda va a prueba; con una o ninguna, todo queda en entrenamiento. Resultan 1.560 interacciones de entrenamiento, 114 de validación y 324 de prueba, y ninguna interacción de prueba se usa para entrenar. Una salvedad: solo el historial de visitas trae fecha; las reseñas no, y las ubicamos antes del historial por convención, así que el orden «temporal» es parcialmente un supuesto. Las variables derivadas (popularidad y calificación media en entrenamiento) se calculan solo con el conjunto de entrenamiento.

### 5.4 Modelos

- **Popularidad:** el mismo ranking para todos, combinando la frecuencia en entrenamiento (70 %) y la popularidad del catálogo (30 %).
- **Filtrado colaborativo:** factorización de matrices por SVD truncada con 16 factores sobre la matriz centrada por usuario (Koren et al., 2009), $\hat r_{ui}=\mu_u+\mathbf{p}_u^\top\mathbf{q}_i$.
- **Red neuronal híbrida de dos torres:** inspirada en el filtrado colaborativo neuronal (He et al., 2017). La torre de usuario combina un *embedding* de identidad $\mathbf{e}_u\in\mathbb{R}^d$ con una proyección de sus variables de contenido; la de destino hace lo mismo con tipo, estado, época y popularidad. Las representaciones se fusionan como $[\mathbf{h}_u,\mathbf{h}_i,\mathbf{h}_u\odot\mathbf{h}_i]$ y pasan por un perceptrón con normalización por capa, ReLU y dropout hasta $\hat y_{ui}=\sigma(f(\mathbf{h}_u,\mathbf{h}_i))$ (Figura 27).

![Figura 27](../modulo3_recomendacion/figures/m3_arquitectura_red.png)
*Figura 27. Arquitectura del recomendador neuronal híbrido. Fuente: elaboración propia.*

**Pérdida.** Modelamos cada interacción como una variable de Bernoulli, $y_{ui}\sim\text{Bernoulli}(\hat y_{ui})$. Como solo se observan positivos, por cada uno se muestrean 4 destinos no visitados como negativos. La log-verosimilitud negativa es la entropía cruzada binaria:

$$L=-\sum_{(u,i)\in\mathcal{D}^+}\log\hat y_{ui}-\sum_{(u,j)\in\mathcal{D}^-}\log(1-\hat y_{uj}) .$$

**Justificación de las decisiones.** La dimensión de los *embeddings* se buscó entre 8 y 32 y ganó la menor (8): con 1,6 interacciones de entrenamiento por usuario no hay señal para estimar más dimensiones. Cuatro negativos por positivo es un compromiso habitual entre costo y señal, y la búsqueda no mostró ventaja con 2 o 6. Durante el entrenamiento se anula al azar el *embedding* de identidad para que la red aprenda a recomendar solo con el contenido, lo que permite atender usuarios nuevos.

**Métricas.** Para un usuario con relevantes $R_u$ y lista recomendada de tamaño $K$: $\text{Precision@}K=|R_u\cap\text{top}_K|/K$, $\text{Recall@}K=|R_u\cap\text{top}_K|/|R_u|$ y $\text{NDCG@}K=\text{DCG@}K/\text{IDCG@}K$ con $\text{DCG@}K=\sum_{k=1}^{K}\text{rel}_k/\log_2(k+1)$ (Järvelin y Kekäläinen, 2002). La cobertura es la fracción del catálogo que aparece en alguna lista, y la concentración se mide con el índice de Gini de las apariciones por destino.

### 5.5 Resultados

La búsqueda aleatoria probó 20 configuraciones de la red en 153 s (Figura 29); las referencias se ajustaron una vez. La configuración final (dimensión 8, capas de 128 y 64 unidades, dropout de 0,2) tiene 28.449 parámetros, frente a 1.000 de popularidad y 32.000 de la factorización. La Figura 28 muestra sus curvas de aprendizaje.

![Figura 28](../modulo3_recomendacion/figures/m3_curvas_aprendizaje.png)
*Figura 28. Curvas de aprendizaje de la red y época de parada temprana. Fuente: elaboración propia.*

![Figura 29](../modulo3_recomendacion/figures/m3_busqueda_hiperparametros.png)
*Figura 29. Desempeño en validación de las 20 configuraciones probadas. Fuente: elaboración propia.*

| Modelo | Precision@10 | Recall@10 | NDCG@10 | Cobertura@10 | Gini@10 | Aciertos (de 324) |
|---|---|---|---|---|---|---|
| Azar (esperado) | 0,0010 | 0,0100 | — | — | — | 3,2 |
| Popularidad | 0,0012 | 0,0123 | 0,0063 | 1,1 % | 0,990 | 4 |
| Filtrado colaborativo (SVD) | 0,0006 | 0,0062 | 0,0020 | 23,1 % | 0,929 | 2 |
| Red neuronal (modelo desplegado) | 0,0015 | 0,0154 | 0,0070 | 19,3 % | 0,955 | 5 |
| Red neuronal (media ± desv. est., 30 semillas) | 0,0012 ± 0,0006 | 0,0116 ± 0,0063 | 0,0057 ± 0,0030 | 11,9 % ± 4,8 % | — | 3,8 |

*Tabla 8. Desempeño en prueba del Módulo 3 (324 usuarios, catálogo de 1.000 destinos). Fuente: elaboración propia.*

La lectura honesta de la Tabla 8 es que **ningún modelo se distingue del azar**. Con un relevante por usuario y 1.000 destinos, recomendar 10 al azar acierta en promedio 3,2 de los 324 usuarios; popularidad acierta 4, la red desplegada 5 y la red promedia 3,8 en 30 semillas, con un rango de 0 a 11 aciertos (NDCG@10 de 0 a 0,0154). La desviación entre semillas es mayor que cualquier diferencia entre modelos (Figura 30), y lo mismo ocurre para todo $K$ (Figura 31).

![Figura 30](../modulo3_recomendacion/figures/m3_semillas_boxplot.png)
*Figura 30. NDCG@10 de la red en 30 semillas frente a los modelos de referencia. Fuente: elaboración propia.*

![Figura 31](../modulo3_recomendacion/figures/m3_metricas_por_k.png)
*Figura 31. Precision, Recall y NDCG en función de K para cada modelo. Fuente: elaboración propia.*

Lo único que diferencia con claridad a los modelos es la cobertura: popularidad recomienda los mismos 11 destinos a todos y la red reparte sobre el 19 % del catálogo (Figura 32).

![Figura 32](../modulo3_recomendacion/figures/m3_cobertura_concentracion.png)
*Figura 32. Cobertura del catálogo y concentración de las recomendaciones según K. Fuente: elaboración propia.*

**Usuarios con pocas y muchas interacciones.** Con menos de 5 interacciones de entrenamiento (318 usuarios), el NDCG@10 es 0,0071 para la red, 0,0044 para popularidad y 0,0020 para SVD. Con 5 o más solo hay 6 usuarios; popularidad acierta en 2 de ellos y los otros modelos en ninguno. Ninguna de las dos comparaciones es concluyente con esos tamaños.

**Cinco perfiles.** La Tabla 9 muestra las recomendaciones para cinco usuarios distintos, mostrando cada nombre de destino una sola vez.

| Usuario | Preferencias | Grupo | Historial (entrenamiento) | Recomendados, en orden |
|---|---|---|---|---|
| 454 | Beaches, Historical | 2 adultos | Goa Beaches, Kerala Backwaters, Taj Mahal, Leh Ladakh (×2) | Goa Beaches, Kerala Backwaters, Taj Mahal, Jaipur City, Leh Ladakh |
| 234 | City, Historical | 1 adulto | Goa Beaches (×2), Taj Mahal, Kerala Backwaters, Leh Ladakh | Goa Beaches, Kerala Backwaters, Jaipur City, Leh Ladakh, Taj Mahal |
| 20 | Nature, Adventure | 2 adultos | Jaipur City, Kerala Backwaters (×2), Taj Mahal (×2) | Goa Beaches, Kerala Backwaters, Jaipur City, Leh Ladakh, Taj Mahal |
| 994 | Beaches, Historical | 1 adulto, 2 niños | Goa Beaches | Jaipur City, Goa Beaches, Kerala Backwaters, Taj Mahal, Leh Ladakh |
| 999 | City, Historical | 2 adultos, 2 niños | Leh Ladakh | Goa Beaches, Kerala Backwaters, Jaipur City, Leh Ladakh, Taj Mahal |

*Tabla 9. Recomendaciones para cinco usuarios con perfiles distintos. Fuente: elaboración propia.*

Las recomendaciones **no tienen mucho sentido como personalización**: el orden es casi el mismo para todos (Goa Beaches primero en cuatro de cinco) y no sigue las preferencias; al usuario 20, que prefiere naturaleza y aventura, se le sugiere primero una playa. Además, como el catálogo repite los mismos 5 nombres con identificadores distintos, el sistema «recomienda» destinos que el usuario ya visitó bajo otro identificador. Para un uso real habría que unificar el catálogo a 5 destinos, con lo cual el problema dejaría de necesitar un recomendador.

![Figura 33](../modulo3_recomendacion/figures/m3_embeddings_destinos_2d.png)
*Figura 33. Proyección t-SNE de los embeddings de los destinos, coloreados por tipo. Fuente: elaboración propia.*

La proyección t-SNE (van der Maaten y Hinton, 2008) de la Figura 33 agrupa los destinos por tipo. Esto se debe a que la representación incluye las variables de contenido del destino (el tipo entra como variable de entrada), no a que la red haya descubierto afinidades a partir de las interacciones.

### 5.6 Preguntas de negocio

**1. Usuarios nuevos.** Simulamos usuarios nuevos ocultando la identidad y el historial de los 324 usuarios de prueba y comparamos dos estrategias: popularidad global (NDCG@10 de 0,0053, 3 aciertos, cobertura de 1,0 %) y la red usando solo las variables de contenido (0,0080, 7 aciertos, cobertura de 14,8 %). La diferencia es de 4 aciertos y no es concluyente. Recomendamos popularidad para arrancar, por simple y transparente, y preguntar las preferencias en el registro para poder evaluar la segunda estrategia con datos reales.

**2. Concentración.** Sí, las recomendaciones concentran: con $K=10$ el índice de Gini es 0,99 para popularidad y 0,955 para la red, y el 10 % de destinos más recomendados recibe el 100 % y el 96 % de las apariciones. Si la empresa siguiera estas listas enviaría a casi todos sus clientes a los mismos destinos, saturaría los cupos de esos paquetes y dejaría sin demanda al resto. Para una oferta con cupos convendría limitar cuántas veces se recomienda cada destino o añadir un término de diversidad.

**3. Campaña.** Para promocionar un solo destino, el modelo señala Goa Beaches y, con un umbral de afinidad de 0,26, una audiencia de 463 usuarios (46 % de la base). Con los supuestos de la configuración (apertura de correo de 28 %, conversión base de 4 % y un factor de 2,5 por afinidad) resultan 13 conversiones esperadas. Esa cifra depende casi por completo de los supuestos: las tasas no provienen de datos de la empresa y, dado que el modelo no supera al azar, el factor de 2,5 no está respaldado. La estimación prudente es usar solo la conversión base: $463\times0{,}28\times0{,}04\approx5$ conversiones.
