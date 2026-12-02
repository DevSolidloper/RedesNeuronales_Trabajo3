## 4. Módulo 2: clasificación de conducción distractiva

### 4.1 Caso de uso

Una cámara fija en la cabina toma una imagen del conductor cada pocos segundos y un computador embebido la clasifica. Si la probabilidad de distracción supera un umbral durante varias imágenes seguidas, suena un aviso en la cabina; los eventos repetidos llegan al centro de control para retroalimentación posterior. Las restricciones son las del vehículo: cómputo limitado y sin GPU, sin conexión garantizada (la inferencia es local) y latencia de menos de un segundo. Por eso elegimos redes livianas: la red final tiene 394.389 parámetros y clasifica una imagen en menos de 10 ms en una CPU de portátil.

### 4.2 Datos

Usamos el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024), descrito por Afridi et al. (2025). Según el artículo, se fotografió a 178 conductores de carros particulares y buses durante 30 días en Savar y Ashulia (Bangladesh) con un iPhone 11 y un Motorola Edge 50 Fusion, y el aumento de datos se aplicó durante el entrenamiento de los autores, no antes de publicar. El archivo contiene 7.276 imágenes válidas (10 archivos vacíos se excluyeron) en cinco clases (Tabla 4).

| Clase | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
| Conducción segura | 1.154 | 259 | 266 | 1.679 |
| Giro | 932 | 200 | 207 | 1.339 |
| Escribir en el teléfono | 1.073 | 258 | 230 | 1.561 |
| Hablar por teléfono | 1.037 | 244 | 232 | 1.513 |
| Otros comportamientos riesgosos | 822 | 176 | 186 | 1.184 |
| **Total** | **5.018** | **1.137** | **1.121** | **7.276** |

*Tabla 4. Imágenes por clase y partición. Fuente: elaboración propia a partir de Afridi et al. (2024).*

Las clases están razonablemente balanceadas (Figura 15) y la Figura 17 muestra ejemplos de cada una. Encontramos cuatro discrepancias entre el artículo y los archivos, que documentamos porque condicionan las conclusiones:

1. El artículo declara una resolución uniforme de 400×600 píxeles. En el archivo, 6.629 imágenes (91,1 %) son de 640×480 y hay 32 resoluciones distintas, hasta 3.072×4.096.
2. Solo 436 imágenes conservan metadatos EXIF de los dos teléfonos citados; las 6.840 restantes no traen metadatos de cámara.
3. Hay 200 imágenes PNG que el artículo no menciona, y los conteos de dos clases difieren en 4 y 6 imágenes.
4. En las imágenes de 640×480 que revisamos, el vehículo tiene el volante a la izquierda y la foto se toma desde el puesto del copiloto, mientras que en Bangladesh se conduce con el volante a la derecha. Es una observación visual sobre una muestra pequeña y no la verificamos de forma sistemática, pero sugiere que parte del conjunto podría provenir de otra fuente.

![Figura 15](../modulo2_conduccion/figures/m2_distribucion_clases.png)
*Figura 15. Distribución de imágenes por clase. Fuente: elaboración propia.*

![Figura 17](../modulo2_conduccion/figures/m2_ejemplos_clases.png)
*Figura 17. Ejemplos representativos de cada clase. Fuente: imágenes de Afridi et al. (2024).*

**Hipótesis sobre las clases difíciles.** Antes de modelar esperábamos que «otros» fuera la clase más difícil, por ser heterogénea (beber, voltear, somnolencia), que beber se confundiera con hablar por teléfono (mano cerca de la cara) y que escribir se confundiera con conducción segura cuando el teléfono queda bajo o tapado. La Sección 4.6 muestra que las tres se cumplieron.

### 4.3 Partición sin fuga de información

El hallazgo central del análisis descriptivo es que el conjunto está formado por fotogramas casi consecutivos de las mismas sesiones. Con una partición aleatoria por imagen (80/10/10), 1.225 de las 1.455 imágenes de validación y prueba (84 %) tendrían un casi duplicado en entrenamiento según el hash perceptual, y el modelo sería evaluado sobre imágenes que prácticamente memorizó.

Para evitarlo agrupamos las imágenes y asignamos **grupos completos** a una sola partición. Dos imágenes quedan en el mismo grupo si cumplen cualquiera de estas condiciones: mismo hash SHA-256; distancia de Hamming entre hashes perceptuales (pHash de 64 bits) menor o igual que 4, incluida la versión en espejo; similitud coseno de *embeddings* de una ResNet-18 mayor o igual que 0,95; o fecha EXIF a 2 segundos o menos. Los grupos que superan el 15 % del conjunto van completos a entrenamiento (hay uno encadenado de 3.015 imágenes). Los umbrales se eligieron como la combinación más protectora que aún dejaba particiones utilizables.

La verificación (Figura 18) recorre todos los pares de imágenes de particiones distintas: hay **0 pares** con hash idéntico, pHash dentro del umbral, coseno sobre el umbral o fecha EXIF cercana; la distancia de Hamming mínima entre particiones es 6 y el coseno máximo, 0,9499. Queda una limitación: el conjunto no trae identificador de conductor, así que un mismo conductor puede aparecer en otra sesión en particiones distintas. La Figura 16 muestra el balance resultante.

![Figura 16](../modulo2_conduccion/figures/m2_distribucion_particiones.png)
*Figura 16. Distribución de clases por partición. Fuente: elaboración propia.*

![Figura 18](../modulo2_conduccion/figures/m2_verificacion_fuga.png)
*Figura 18. Verificación de fuga: pares casi duplicados entre particiones con la partición por grupos y con una aleatoria por imagen. Fuente: elaboración propia.*

También verificamos que no hubiera un atajo por metadatos: una regresión logística que solo ve resolución, formato, brillo y nitidez obtiene F1 macro 0,24 en prueba, frente a 0,20 del azar. El atajo existe pero es débil.

### 4.4 Modelos

- **Referencia.** Regresión logística multinomial sobre las 960 características de una MobileNetV3-Large (Howard et al., 2019) preentrenada en ImageNet (Deng et al., 2009) y congelada, con imágenes de 160 px y la constante de regularización $C$ elegida en validación (4.805 parámetros entrenables).
- **Red convolucional desde cero.** Cinco etapas de convolución 3×3, normalización por lotes, ReLU y *max-pooling* (16, 32, 64, 128 y 256 canales), promedio global, dropout de 0,3 y capa lineal; entrada de 128 px y 394.389 parámetros (Figura 19).
- **Ajuste fino.** MobileNetV3-Large con los dos últimos bloques descongelados (957.685 parámetros entrenables de 2.976.757), tasa de aprendizaje de $10^{-4}$ en la base y $10^{-3}$ en la cabeza.

Las dos redes usan AdamW, programación coseno con una época de calentamiento, hasta 15 épocas y parada temprana por F1 macro de validación. La imagen se reduce con *letterbox* (se conserva la proporción y se rellena) para no recortar el teléfono cuando está cerca del borde.

![Figura 19](../modulo2_conduccion/figures/m2_arquitectura_cnn_cero.png)
*Figura 19. Arquitectura de la red convolucional: forma de salida y parámetros por bloque. Fuente: elaboración propia.*

**Fundamentación.** La convolución de una entrada $X$ con un filtro $K$ de tamaño $k\times k$ produce $Y_{c}(i,j)=b_c+\sum_{c'}\sum_{u,v}K_{c,c'}(u,v)\,X_{c'}(i+u,j+v)$; el *max-pooling* toma el máximo de cada ventana 2×2 y el promedio global reduce cada mapa a su media. La salida usa softmax, y la pérdida se deriva de la verosimilitud multinomial: si $y_i$ es la clase de la imagen $i$ y $p_{ik}$ la probabilidad predicha,

$$\mathcal{L}(\theta)=\prod_i\prod_k p_{ik}^{\,\mathbb{1}[y_i=k]}\ \Rightarrow\ -\log\mathcal{L}=-\sum_i \log p_{i,y_i},$$

que es la entropía cruzada. Su gradiente respecto de los logits es $p_{ik}-\mathbb{1}[y_i=k]$. En el ajuste fino los parámetros se dividen en $\theta=(\theta_{\text{cong}},\theta_{\text{base}},\theta_{\text{cab}})$: los primeros no se actualizan y los otros dos usan tasas distintas, $\eta_{\text{base}}<\eta_{\text{cab}}$, para no destruir lo aprendido en ImageNet. El aumento aplica a cada imagen una transformación afín aleatoria (rotación de ±8°, escala de 0,9 a 1,1, traslación de ±5 %) y cambios de brillo (±25 %), contraste (±25 %) y saturación (±15 %). No volteamos horizontalmente, porque cambia el lado del volante y la mano del teléfono.

**Métricas.** Para la clase $k$: precisión $=TP_k/(TP_k+FP_k)$, sensibilidad $=TP_k/(TP_k+FN_k)$, $F1_k$ su media armónica; el F1 macro promedia los $F1_k$ sin ponderar y la exactitud es la fracción de aciertos.

### 4.5 Comparación justa

Los tres modelos usan el mismo preprocesamiento y las mismas particiones. La Tabla 5 reúne desempeño, complejidad y presupuesto.

| Modelo | Exactitud | F1 macro | Parámetros entrenables | Configuraciones probadas | Tiempo de entrenamiento |
|---|---|---|---|---|---|
| Azar estratificado | 0,206 | 0,202 | — | — | — |
| Regresión logística (referencia) | 0,486 | 0,483 | 4.805 | 5 valores de $C$ | 126 s |
| Ajuste fino (MobileNetV3-Large) | 0,510 | 0,522 | 957.685 | 1 | 1.052 s |
| CNN desde cero (semilla 42) | 0,657 | 0,653 | 394.389 | 1 | 797 s |

*Tabla 5. Desempeño en prueba, complejidad y presupuesto de búsqueda del Módulo 2 (una corrida por modelo, CPU). Fuente: elaboración propia.*

{{M2_SEMILLAS}}

Dos requisitos de la regla de comparación justa quedaron **incompletos** en este módulo y lo declaramos: no hicimos búsqueda de hiperparámetros de las redes (se entrenó una configuración por familia, por lo que no hay figura de búsqueda), y el ajuste fino no se repitió con varias semillas. Con una sola corrida del ajuste fino, el orden entre este y la CNN no es concluyente.

![Figura 20](../modulo2_conduccion/figures/m2_curvas_aprendizaje.png)
*Figura 20. Curvas de aprendizaje de las dos redes y época del modelo elegido por parada temprana. Fuente: elaboración propia.*

La Figura 20 muestra el problema de fondo: la pérdida de entrenamiento baja con suavidad mientras la de validación oscila con fuerza. Las dos redes superan 0,9 de exactitud en entrenamiento y quedan entre 0,5 y 0,7 en validación.

**¿Por qué el ajuste fino rinde menos que la red desde cero?** Era lo contrario de lo esperado, así que lo diagnosticamos antes de aceptarlo. Comprobamos que los pesos de ImageNet se cargan (las redes preentrenadas reconocen «cinturón de seguridad» con confianza de 0,60 a 0,97 en nuestras fotos), que la normalización es idéntica a la oficial y que las características coinciden con las de la ruta estándar de torchvision. Ampliar la rejilla de $C$ no cambia el resultado: la logística elige aún más regularización ($C=10^{-4}$) y obtiene F1 de 0,77 en entrenamiento, 0,52 en validación y 0,46 en prueba; con ResNet-18 queda en 0,93, 0,42 y 0,47. No es un error de código: las características separan bien las sesiones vistas y generalizan mal a conductores nuevos. Queda por probar una resolución mayor (224 px), que descartamos por costo de cómputo.

### 4.6 Evaluación del modelo final

Elegimos la red con mayor F1 macro de **validación** (la CNN desde cero). Sus resultados en prueba están en la Tabla 6 y la Figura 22.

| Clase | Precisión | Sensibilidad | F1 | n |
|---|---|---|---|---|
| Conducción segura | 0,584 | 0,718 | 0,644 | 266 |
| Giro | 0,517 | 0,787 | 0,625 | 207 |
| Escribir en el teléfono | 0,942 | 0,704 | 0,806 | 230 |
| Hablar por teléfono | 0,962 | 0,647 | 0,773 | 232 |
| Otros | 0,464 | 0,376 | 0,415 | 186 |

*Tabla 6. Métricas por clase en prueba de la CNN desde cero (exactitud 0,657; F1 macro 0,653). Fuente: elaboración propia.*

![Figura 22](../modulo2_conduccion/figures/m2_matriz_confusion.png)
*Figura 22. Matriz de confusión del mejor modelo en el conjunto de prueba. Fuente: elaboración propia.*

Cuando el modelo predice uso del teléfono casi siempre acierta (precisión de 0,94 y 0,96), pero deja pasar cerca de un tercio de los casos. «Otros» es la clase más débil, como anticipamos.

**Interpretabilidad.** Usamos Grad-CAM (Selvaraju et al., 2017): para la clase $c$ y los mapas de activación $A^k$ de la última etapa convolucional, $\alpha_k^c=\frac{1}{Z}\sum_{i,j}\partial y^c/\partial A^k_{ij}$ y el mapa es $\text{ReLU}(\sum_k\alpha_k^cA^k)$. Lo elegimos porque no requiere modificar ni reentrenar la red y localiza la evidencia de una clase concreta. Las Figuras 24 y 25 muestran 10 aciertos y 10 errores.

![Figura 24](../modulo2_conduccion/figures/m2_gradcam_aciertos.png)
*Figura 24. Diez imágenes de prueba bien clasificadas (dos por clase) y su mapa Grad-CAM. Fuente: elaboración propia.*

![Figura 25](../modulo2_conduccion/figures/m2_gradcam_errores.png)
*Figura 25. Diez imágenes de prueba mal clasificadas (los dos errores más confiados de cada clase real) y su mapa Grad-CAM. Fuente: elaboración propia.*

En los aciertos el modelo se apoya en el conductor: manos, volante, torso y la zona de la cara y el teléfono, no en el fondo del vehículo. Los errores tienen explicaciones reconocibles:

- **«Otros» → hablar por teléfono** (dos casos): el conductor bebe de un vaso y la mano junto a la cara se parece a sostener un teléfono; el mapa se concentra en esa zona.
- **Escribir o hablar → conducción segura** (cuatro casos): el teléfono es pequeño o queda tapado y, a 128 px, ocupa muy pocos píxeles; el modelo mira el volante y los brazos, que están en posición normal.
- **Giro → «otros»** (dos casos): el brazo cruzado sobre el volante se confunde con alcanzar un objeto.
- **Conducción segura → giro u «otros»** (dos casos): uno es una foto vertical tomada desde otro ángulo, distinto al de la mayoría del entrenamiento.

### 4.7 Preguntas de negocio

**1. Política de alertas.** Agrupamos *con alerta* escribir, hablar y «otros», porque en las tres el conductor aparta una mano o la vista de forma sostenida; y *sin alerta* conducción segura y giro, que es una maniobra normal. La alerta se dispara cuando $P(\text{alerta})=P(\text{escribir})+P(\text{hablar})+P(\text{otros})$ supera un umbral. La Tabla 7 y la Figura 23 muestran los errores por cada 1.000 imágenes de prueba (el 57,8 % son de clases con alerta).

| Umbral | Falsas alarmas por 1.000 | Distracciones no detectadas por 1.000 | Sensibilidad | Precisión |
|---|---|---|---|---|
| 0,05 | 299 | 3 | 0,995 | 0,658 |
| 0,10 | 266 | 18 | 0,969 | 0,678 |
| **0,20** | **174** | **77** | **0,867** | **0,742** |
| 0,30 | 103 | 144 | 0,752 | 0,809 |
| 0,50 | 45 | 187 | 0,676 | 0,898 |
| 0,70 | 10 | 224 | 0,613 | 0,973 |
| 0,90 | 0 | 279 | 0,517 | 1,000 |

*Tabla 7. Errores de la alerta según el umbral en el conjunto de prueba. Fuente: elaboración propia.*

![Figura 23](../modulo2_conduccion/figures/m2_alertas_umbral.png)
*Figura 23. Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes según el umbral de alerta. Fuente: elaboración propia.*

El umbral depende del costo relativo de cada error. Suponiendo que una distracción no detectada cuesta cinco veces una falsa alarma, el umbral de menor costo en **validación** es 0,20, que en prueba deja 77 distracciones sin detectar y 174 falsas alarmas por cada 1.000 imágenes. Con esas cifras no recomendamos una alerta sonora por imagen: 174 falsas alarmas por 1.000 harían que los conductores la ignoraran. Recomendamos exigir varias imágenes consecutivas sobre el umbral antes de avisar y usar el sistema para retroalimentación, no para sanciones automáticas.

**2. Generalización.** Esperamos que el desempeño **baje** en una flota colombiana, por tres razones: el modelo ya pierde cerca de 30 puntos de exactitud entre entrenamiento y prueba, es decir, al pasar a sesiones no vistas del mismo conjunto; las cabinas de buses intermunicipales, la posición de la cámara y la iluminación (noche, túneles, contraluz) difieren; y el origen de parte de las imágenes es incierto (Sección 4.2). Antes de implementar proponemos: (a) un piloto en pocos vehículos para recolectar y etiquetar imágenes propias con consentimiento de los conductores; (b) evaluar con partición **por conductor**; (c) medir falsas alarmas por hora de conducción, que es lo que percibe el conductor; y (d) reajustar el modelo con esos datos y repetir la medición.

**3. Medidas preventivas.** El uso del teléfono suma el 42 % de las imágenes y es lo que el modelo detecta con mayor precisión, así que las medidas de mayor efecto apuntan ahí: soporte fijo y manos libres obligatorios, bloqueo de notificaciones durante la marcha y pausas programadas para llamadas. Como «otros» (beber, voltear, somnolencia) es lo que peor detecta el modelo, esos riesgos no deben dejarse a la cámara: requieren pausas activas, hidratación en las paradas y control de jornada y descanso.
