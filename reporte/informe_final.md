# Sistema inteligente para una empresa de transporte: pronóstico de demanda, conducción distractiva y recomendación de destinos

**Trabajo 3 — Redes neuronales y algoritmos bioinspirados (2026-02)**
Universidad Nacional de Colombia, Facultad de Minas, Departamento de Ciencias de la Computación y de la Decisión

**Equipo:** Tomás Gómez Cardona, Sebastián Ocampo Galvis, Juan Felipe Miranda Arciniegas, Ana Sofía Gómez Zapata y Juan José Baena García.

**Entrada publicada (blog):** <https://rpubs.com/juan0911miranda/Trabajo3RNA>\
**Repositorio:** <https://github.com/sebocg10/RedesNeuronales_Trabajo3>\
**Aplicación web:** <https://devsolidloper-redesneuronales-trabajo3-appapp-3d5pg8.streamlit.app/>\
**Video promocional:** <https://canva.link/bpgfo6vqn43mqgq>\
**Videos de contribución individual:** <https://canva.link/pv66hs8upjegurm>

---

## 1. Resumen

Una empresa de transporte intermunicipal necesita tres cosas: saber cuántos pasajeros tendrá en cada ruta durante los próximos 30 días y con qué flota atenderlos, detectar conductores distraídos y sugerir destinos a sus clientes. Construimos un módulo para cada problema y los integramos en una aplicación web. En cada uno comparamos redes neuronales con modelos de referencia sobre los mismos datos y particiones. Los resultados principales son:

- **Demanda (Módulo 1).** Las redes sí aportan: el perceptrón multicapa reduce el MASE de prueba de 1,17 (el mejor modelo de referencia) a alrededor de 0,96, con poca variación entre 30 semillas. Dimensionar la flota con la red en lugar del modelo estadístico baja la demanda sin atender de 4,1 % a 1,2 %, y la red recurrente anticipa el pico de fin de año.
- **Conducción distractiva (Módulo 2).** El resultado es modesto y lo reportamos así: evaluadas con conductores y sesiones que no vieron, las redes alcanzan un F1 macro de 0,569 en promedio de 30 semillas (la red convolucional desde cero), frente a 0,437 de la referencia. Una partición aleatoria por imagen habría dado cifras muy superiores, pero infladas por fuga de información: el 84 % de las imágenes de validación y prueba tendría un casi duplicado en entrenamiento.
- **Recomendación (Módulo 3).** Ningún modelo supera de forma demostrable al azar. Los datos son sintéticos y las interacciones no tienen estructura aprovechable; la red neuronal solo aporta mayor cobertura del catálogo. Lo documentamos como un resultado negativo.

La lección transversal es que la forma de evaluar pesa más que la arquitectura: dos de los tres módulos habrían mostrado resultados excelentes y falsos con una partición descuidada.

## 2. Fundamentación matemática común

### 2.1 Neurona artificial y funciones de activación

Una neurona calcula una combinación afín de sus entradas $\mathbf{x}\in\mathbb{R}^n$ y le aplica una función no lineal $\phi$:

$$a = \phi(z), \qquad z = \mathbf{w}^\top \mathbf{x} + b .$$

Una capa densa aplica lo mismo en forma matricial, $\mathbf{a}^{(l)} = \phi(\mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)})$. Las activaciones que usamos se resumen en la Tabla 1:

| Activación | Definición | Dónde se usa |
|---|---|---|
| ReLU | $\phi(z)=\max(0,z)$ | capas ocultas de los tres módulos |
| Sigmoide | $\sigma(z)=1/(1+e^{-z})$ | compuertas de la GRU; salida del recomendador |
| Tangente hiperbólica | $\tanh(z)$ | estado candidato de la GRU |
| Softplus | $\phi(z)=\log(1+e^{z})$ | salidas positivas del pronóstico (media y exceso del cuantil) |
| Softmax | $p_k = e^{z_k}/\sum_j e^{z_j}$ | salida del clasificador de imágenes |

*Tabla 1. Funciones de activación utilizadas. Fuente: elaboración propia.*

### 2.2 Retropropagación

El entrenamiento minimiza una pérdida $L(\theta)$ por descenso de gradiente. La retropropagación (Rumelhart et al., 1986) calcula el gradiente aplicando la regla de la cadena desde la salida hacia la entrada. Con $\boldsymbol{\delta}^{(l)} = \partial L/\partial \mathbf{z}^{(l)}$:

$$\boldsymbol{\delta}^{(L)} = \nabla_{\mathbf{a}^{(L)}}L \odot \phi'(\mathbf{z}^{(L)}), \qquad
\boldsymbol{\delta}^{(l)} = \big(\mathbf{W}^{(l+1)\top}\boldsymbol{\delta}^{(l+1)}\big)\odot \phi'(\mathbf{z}^{(l)}),$$

$$\frac{\partial L}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)}\,\mathbf{a}^{(l-1)\top}, \qquad \frac{\partial L}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)} .$$

En las redes recurrentes el mismo cálculo se despliega a lo largo de los pasos de tiempo, y en las convolucionales los pesos compartidos acumulan el gradiente de todas las posiciones.

### 2.3 Optimizadores

Usamos Adam (Kingma y Ba, 2015) y su variante AdamW (Loshchilov y Hutter, 2019). Con gradiente $g_t$, tasa de aprendizaje $\eta$ y constantes $\beta_1,\beta_2,\epsilon$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,$$

$$\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\qquad \theta_t = \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} .$$

AdamW separa el decaimiento de pesos de la actualización adaptativa: $\theta_t \leftarrow \theta_t - \eta\lambda\theta_{t-1}$.

### 2.4 Regularización

- **Decaimiento de pesos (L2):** penaliza $\tfrac{\lambda}{2}\lVert\theta\rVert^2$ (o, en AdamW, encoge los pesos en cada paso).
- **Dropout (Srivastava et al., 2014):** en entrenamiento cada activación se anula con probabilidad $p$ y el resto se escala por $1/(1-p)$; en inferencia no se aplica.
- **Parada temprana:** se conserva el modelo de la época con mejor métrica de validación y se detiene tras un número fijo de épocas sin mejora.
- **Normalización por lotes (Ioffe y Szegedy, 2015):** $\hat x = (x-\mu_B)/\sqrt{\sigma_B^2+\epsilon}$, $y=\gamma\hat x+\beta$, con media y varianza del lote en entrenamiento y promedios móviles en inferencia. La **normalización por capa** (Ba et al., 2016) hace lo mismo sobre las unidades de cada ejemplo.
- **Aumento de datos** (Módulo 2) y **muestreo de negativos** (Módulo 3), descritos en sus secciones.

Las búsquedas de hiperparámetros son aleatorias (Bergstra y Bengio, 2012): con un presupuesto fijo exploran más valores distintos de cada hiperparámetro que una rejilla, y el presupuesto queda explícito. Los modelos se implementaron en PyTorch (Paszke et al., 2019) y scikit-learn (Pedregosa et al., 2011).

## 3. Módulo 1: pronóstico de demanda y planeación de la operación

### 3.1 Caso de uso

El jefe de operaciones programa cada mes la flota y los turnos de conductores del mes siguiente. Necesita, con 30 días de anticipación, cuántos pasajeros habrá por ruta y por día. En ese momento solo conoce la demanda histórica hasta el día anterior y el calendario futuro (día de la semana, festivos, puentes, temporadas), que es determinista. Esa es la regla de información de todos los modelos: para pronosticar $t+1,\dots,t+30$ solo se usa la historia hasta $t$ y el calendario; el código verifica con aserciones que ninguna entrada tenga fecha posterior a $t$.

### 3.2 Datos

Usamos el conjunto «Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera» (Superintendencia de Transporte, 2021), con 49.202.812 registros y 10 variables: terminal, clase de vehículo, nivel de servicio, municipio de origen y de destino de la ruta, fecha y hora del despacho, tipo de despacho, número de despachos y número de pasajeros. Los municipios se identifican con la codificación DIVIPOLA (Departamento Administrativo Nacional de Estadística, 2024). Analizamos del 1 de enero de 2021 al 31 de marzo de 2026.

Encontramos estas inconsistencias entre el diccionario y los datos:

- `clase_vehiculo` se describe como «identificador numérico» y contiene texto (BUS, MICROBUS, …).
- `tipo_despacho` se describe con códigos 1 y 2 y contiene ORIGEN y TRANSITO.
- `municipio_destino_ruta` se describe como código del «departamento» de destino y es un municipio.
- `nivel_servicio` incluye «PREFERENCIAL DE LUJO», que no está en el diccionario.
- Hay fechas imposibles (hasta el año 6202).
- Hay periodos casi sin reporte que la fuente no advierte: casi todo 2024, diciembre de 2025, abril de 2026 y mayo de 2021.

**Rutas.** Una ruta es un par ordenado de municipios (origen, destino), sumando todas sus terminales; cada sentido es una serie distinta. Elegimos los cinco pares de ida y vuelta con más pasajeros y datos en el primer y último mes: Bogotá–Villavicencio, Armenia–Pereira, Pasto–Ipiales, Duitama–Sogamoso y Bogotá–Girardot (10 series, Figura 1).

![Figura 1](../modulo1_demanda/figures/m1_series_rutas.png)
*Figura 1. Pasajeros diarios de las 10 rutas analizadas; en gris, los periodos con reporte incompleto. Fuente: elaboración propia a partir de Superintendencia de Transporte (2021).*

### 3.3 Construcción de las series

La variable objetivo es el número de pasajeros por ruta y por día con tipo de despacho ORIGEN, es decir, quienes abordan en la terminal de origen. Los días sin registro quedan como faltantes, no como cero. Las anomalías se marcan sin eliminarlas: día completo en cero con despachos, más del 50 % de los despachos del día con cero pasajeros, ocupación imposible y atípicos por puntaje robusto (mediana y desviación absoluta mediana móviles). El 13 % de los registros de la fuente son despachos con cero pasajeros, así que un registro aislado en cero no es anomalía. Las dos primeras banderas se interpretan como fallas de reporte y esos días se **excluyen de la pérdida y de las métricas** (por ejemplo, Villavicencio → Bogotá del 14 al 28 de marzo de 2022: despachos normales con casi cero pasajeros). En las entradas, los huecos de hasta 7 días se interpolan y el resto se copia del mismo día de la semana anterior, siempre con datos anteriores al origen.

La partición es temporal: entrenamiento 2021–2022, validación enero a junio de 2023, **prueba julio a diciembre de 2023** (incluye la temporada alta de fin de año) y una segunda prueba «fuera de tiempo» de enero de 2025 a marzo de 2026, sin reentrenar. El año 2024 no se usa porque la fuente casi no tiene datos.

### 3.4 Análisis descriptivo e hipótesis

Formulamos las hipótesis antes de ver los resultados y las contrastamos por ruta con intervalos de confianza, usando solo 2021–2023 (Tabla 2). La Figura 2 muestra la descomposición de una ruta.

| Hipótesis | Rutas donde se confirma | Efecto mediano | Veredicto |
|---|---|---|---|
| La demanda difiere entre días de la semana | 10 de 10 | amplitud de 32 % | Confirmada |
| Viernes y domingo son los días más altos | 2 de 10 | +4,7 % | Mixta |
| Los lunes festivos tienen más demanda | 5 de 10 | +2,8 % | Mixta |
| Los viernes víspera de puente tienen más demanda | 7 de 10 | +8,1 % | Mixta |
| La Semana Santa difiere de las semanas vecinas | 7 de 10 | +20,4 % | Mixta |
| El domingo de Resurrección tiene más demanda | 9 de 10 | +45,5 % | Mixta (casi general) |
| Del 15 de diciembre al 15 de enero supera a noviembre | 7 de 10 | +17,4 % | Mixta |
| Las vacaciones de mitad de año superan a mayo | 7 de 10 | +14,0 % | Mixta |
| La demanda creció de 2021 a 2023 (pospandemia) | 10 de 10 | +49,2 % | Confirmada |
| Hay asimetría entre los dos sentidos de un par | 5 de 5 pares | — | Confirmada |

*Tabla 2. Hipótesis sobre los determinantes de la demanda y resultado. Fuente: elaboración propia.*

![Figura 2](../modulo1_demanda/figures/m1_descomposicion.png)
*Figura 2. Descomposición en tendencia y estacionalidad semanal y anual de una ruta. Fuente: elaboración propia.*

Se confirman en todas las rutas el efecto del día de la semana, la recuperación posterior a la pandemia y la asimetría entre sentidos. Los efectos de calendario existen pero dependen de la ruta: son fuertes en las rutas turísticas desde Bogotá (el lunes festivo sube 118 % en Girardot → Bogotá) y débiles o nulos en rutas de movilidad cotidiana como Duitama–Sogamoso. Esto justifica un modelo que reciba la ruta como entrada y pueda aprender efectos distintos para cada una.

### 3.5 Variables exógenas

Solo usamos calendario, que se conoce con cualquier anticipación y se guarda en el repositorio: festivos según la Ley 51 de 1983 (Congreso de Colombia, 1983), con los festivos móviles calculados a partir de la fecha de Pascua; puentes y vísperas; Semana Santa; temporada de fin de año; y el receso escolar de octubre según el Decreto 1373 de 2007 (Ministerio de Educación Nacional, 2007). Las vacaciones de mitad de año (15 de junio a 15 de julio) son un supuesto sin fuente única, porque cada secretaría de educación fija sus fechas.

### 3.6 Modelos

Todos los modelos producen un pronóstico directo de 30 días desde el origen $t$ y usan las mismas entradas, particiones y máscaras.

- **Ingenuo estacional:** $\hat y_{t+h}=y_{t+h-7k}$ con $k=\lceil h/7\rceil$ (el mismo día de la semana más reciente).
- **Ridge:** regresión lineal multisalida con penalización L2 sobre la ventana de rezagos y el calendario.
- **Holt-Winters:** suavizamiento exponencial con estacionalidad semanal (Hyndman y Athanasopoulos, 2021), ajustado por ruta y por origen.
- **Perceptrón multicapa (MLP):** recibe concatenados la ventana de rezagos, el calendario de la ventana y de los 30 días futuros, el rezago anual y un *embedding* de la ruta.
- **Red recurrente (GRU):** codifica la ventana con una GRU (Cho et al., 2014) y, para cada horizonte $h$, un decodificador compartido recibe el estado final, $h$, el calendario de $t+h$, el rezago anual y la ruta.

Entrenamos **un modelo global** para las 10 rutas: comparten patrones (día de la semana, festivos) y así cada parámetro dispone de unas diez veces más muestras. Cada serie se escala por su media de entrenamiento $s_r$.

**Ecuaciones de la GRU.** Con entrada $\mathbf{x}_t$ y estado $\mathbf{h}_{t-1}$:

$$\mathbf{z}_t=\sigma(\mathbf{W}_z\mathbf{x}_t+\mathbf{U}_z\mathbf{h}_{t-1}+\mathbf{b}_z),\qquad \mathbf{r}_t=\sigma(\mathbf{W}_r\mathbf{x}_t+\mathbf{U}_r\mathbf{h}_{t-1}+\mathbf{b}_r),$$

$$\tilde{\mathbf{h}}_t=\tanh\big(\mathbf{W}_h\mathbf{x}_t+\mathbf{r}_t\odot(\mathbf{U}_h\mathbf{h}_{t-1})+\mathbf{b}_h\big),\qquad \mathbf{h}_t=(1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t+\mathbf{z}_t\odot\mathbf{h}_{t-1}.$$

La compuerta de actualización $\mathbf{z}_t$ decide cuánto del estado anterior se conserva y la de reinicio $\mathbf{r}_t$, cuánto del pasado entra al candidato.

**Pérdida para conteos.** Los pasajeros son un conteo, así que modelamos $y\sim\text{Poisson}(\mu)$ con $\mu>0$ garantizado por la salida $\mu=s_r\cdot\text{softplus}(a)$. De $P(y\mid\mu)=\mu^ye^{-\mu}/y!$ se obtiene la log-verosimilitud negativa

$$-\log P(y\mid\mu)=\mu-y\log\mu+\log y!\ ,$$

cuyo último término no depende del modelo y se omite. Frente al error cuadrático, esta pérdida permite que la varianza crezca con la media, como ocurre con los conteos.

**Pérdida cuantílica.** El cuantil $\tau=0{,}9$ se obtiene con una segunda salida, $q=\mu+s_r\cdot\text{softplus}(b)\ge\mu$, y la pérdida *pinball* (Koenker y Bassett, 1978):

$$\rho_\tau(y,q)=\max\big(\tau\,(y-q),\ (\tau-1)\,(y-q)\big).$$

Esta pérdida es la log-verosimilitud negativa de una distribución de Laplace asimétrica, $f(y\mid q)\propto\exp(-\rho_\tau(y,q)/b)$, y su minimizador es el cuantil $\tau$: derivando el valor esperado respecto de $q$ se obtiene $F(q)=\tau$. La pérdida total es la de Poisson más $\lambda$ veces la cuantílica. Para los modelos de referencia, el P90 es el pronóstico más el percentil 90 de sus residuos de **validación** por ruta y bloque de horizonte.

**Métricas.** Con $e_{t}=y_t-\hat y_t$: $\text{MAE}=\frac1n\sum|e_t|$, $\text{RMSE}=\sqrt{\frac1n\sum e_t^2}$ y el error absoluto medio escalado (Hyndman y Koehler, 2006),

$$\text{MASE}=\frac{\text{MAE}}{\frac{1}{T-7}\sum_{t=8}^{T}|y_t-y_{t-7}|},$$

donde el denominador es el error del pronóstico ingenuo estacional dentro de la muestra de entrenamiento de cada ruta; un valor menor que 1 indica que el modelo supera a ese ingenuo a un paso. La **cobertura** del P90 es la fracción de días con $y\le q$, que debería ser cercana a 0,90, y la pérdida cuantílica es el promedio de $\rho_{0,9}$.

### 3.7 Búsqueda de hiperparámetros y comparación justa

Todos los modelos comparten datos, preprocesamiento, particiones y máscaras. La búsqueda es aleatoria y se evalúa con el MASE de validación; la prueba no interviene en ninguna elección. El presupuesto fue de 30 configuraciones para cada red (MLP: 314 s; GRU: 409 s), 7 para Ridge (30 s) y 18 para Holt-Winters (876 s). Se buscó la longitud de la ventana (14, 28 o 56 días), el número de capas y de unidades, el dropout, el optimizador (Adam o AdamW), la tasa de aprendizaje, el decaimiento de pesos, el tamaño de lote y el uso del rezago anual (Figuras 7 y 8). Una diferencia que declaramos: la búsqueda de la GRU se hizo con un máximo de 40 épocas y paciencia de 6, mientras que la del MLP usó 200 y 15, porque con el límite original la búsqueda de la GRU no terminaba en un tiempo razonable.

Las configuraciones finales son un MLP de una capa oculta de 256 unidades con ventana de 14 días (198.540 parámetros, Figura 3) y una GRU de dos capas de 32 unidades con ventana de 56 días y decodificador de 128 unidades (34.858 parámetros, Figura 4). Las Figuras 5 y 6 muestran sus curvas de aprendizaje.

![Figura 3](../modulo1_demanda/figures/m1_arquitectura_mlp.png)
*Figura 3. Arquitectura del MLP final. Fuente: elaboración propia.*

![Figura 4](../modulo1_demanda/figures/m1_arquitectura_rnn.png)
*Figura 4. Arquitectura de la red recurrente final. Fuente: elaboración propia.*

![Figura 5](../modulo1_demanda/figures/m1_curvas_aprendizaje_mlp.png)
*Figura 5. Curvas de aprendizaje del MLP y época elegida por parada temprana. Fuente: elaboración propia.*

![Figura 6](../modulo1_demanda/figures/m1_curvas_aprendizaje_rnn.png)
*Figura 6. Curvas de aprendizaje de la red recurrente y época elegida por parada temprana. Fuente: elaboración propia.*

![Figura 7](../modulo1_demanda/figures/m1_busqueda_mlp.png)
*Figura 7. MASE de validación de las 30 configuraciones del MLP. Fuente: elaboración propia.*

![Figura 8](../modulo1_demanda/figures/m1_busqueda_rnn.png)
*Figura 8. MASE de validación de las 30 configuraciones de la red recurrente. Fuente: elaboración propia.*

### 3.8 Resultados

La evaluación usa origen rodante: un pronóstico de 30 días desde cada día de la partición (155 orígenes en la prueba). La Tabla 3 resume los resultados; las redes se reportan como media y desviación estándar de 30 semillas.

| Modelo | MAE | RMSE | MASE | MASE mejor / peor semilla | Cobertura P90 | Pérdida cuantílica | Parámetros | MASE fuera de tiempo |
|---|---|---|---|---|---|---|---|---|
| Ingenuo estacional | 367,0 | 654,6 | 1,338 | — | 0,886 | 89,2 | 0 | 1,529 |
| Ridge | 306,6 | 457,9 | 1,186 | — | 0,952 | 75,6 | 28.170 | 1,650 |
| Holt-Winters | 325,9 | 550,4 | 1,169 | — | 0,880 | 76,1 | por ruta y origen | 1,306 |
| MLP (30 semillas) | 254,5 ± 5,4 | 408,8 ± 6,9 | **0,957 ± 0,023** | 0,914 / 1,009 | 0,838 ± 0,031 | 63,5 ± 3,0 | 198.540 | 1,106 ± 0,017 |
| GRU (30 semillas) | 286,9 ± 11,3 | 502,1 ± 20,0 | 1,064 ± 0,048 | 0,980 / 1,198 | 0,913 ± 0,015 | 62,4 ± 2,1 | 34.858 | **1,029 ± 0,029** |

*Tabla 3. Desempeño en prueba (julio a diciembre de 2023) y MASE en la prueba fuera de tiempo (enero de 2025 a marzo de 2026). MAE, RMSE y pérdida cuantílica en pasajeros por día. Fuente: elaboración propia.*

![Figura 9](../modulo1_demanda/figures/m1_semillas_boxplot.png)
*Figura 9. MASE de prueba de las redes en 30 semillas frente a los modelos de referencia. Fuente: elaboración propia.*

Las dos redes superan a los tres modelos de referencia en prueba, y la diferencia es mayor que la variación entre semillas: el peor MLP (1,009) sigue por debajo de Holt-Winters (1,169), como muestra la Figura 9. Entre las redes el resultado depende del periodo. El MLP es mejor en la prueba de 2023 y la GRU en la prueba fuera de tiempo, donde además no presenta sesgo. La GRU sobrestima en la prueba (sesgo de +135 pasajeros por día) y por eso su RMSE supera al de Ridge, pero su cuantil queda mejor calibrado (cobertura de 0,913 frente a 0,838 del MLP, con un valor nominal de 0,90).

![Figura 10](../modulo1_demanda/figures/m1_pronostico_vs_real.png)
*Figura 10. Pronóstico frente a demanda real por ruta, con la banda del cuantil alto. Fuente: elaboración propia.*

![Figura 11](../modulo1_demanda/figures/m1_error_horizonte.png)
*Figura 11. Error según el horizonte (días 1 a 30) para cada modelo. Fuente: elaboración propia.*

El error crece con el horizonte en todos los modelos (Figura 11). En MAE de prueba para los días 1–7, 8–14 y 15–30: ingenuo 322, 373 y 385; Ridge 288, 302 y 317; Holt-Winters 281, 332 y 343; MLP 240, 254 y 261; GRU 263, 274 y 303. El MLP es el que menos se degrada. La Figura 10 muestra los pronósticos con su banda, incluida la temporada de fin de año.

**Dos experimentos adicionales.** Primero, una ablación de la pérdida con 10 semillas: con Poisson el MLP obtiene un MASE de 0,950 ± 0,019 y con error cuadrático, 0,979 ± 0,020. La ventaja de la pérdida de conteos existe pero es pequeña, del orden de una desviación estándar. Segundo, el MLP con la configuración inicial se desplomaba fuera de tiempo (MASE de 1,70 y cobertura de 0,55). La causa era el rezago anual: en 2025 nunca está disponible porque falta 2024, y en entrenamiento solo faltaba en 2021, un año de demanda baja, así que la red aprendió «rezago ausente = demanda baja». Al quitar el rezago u ocultarlo al azar durante el entrenamiento, el MASE fuera de tiempo baja a 1,10 y 1,12 (5 semillas por variante). La búsqueda eligió la variante que lo oculta con probabilidad 0,5.

### 3.9 Preguntas de negocio

Los parámetros operativos están en `configs/operacion.yaml` y, salvo donde se cita una norma, son **supuestos de trabajo** que la empresa debe reemplazar por los suyos: sillas por clase de vehículo (automóvil 4, campero y camioneta 8, microbús 19, buseta 28, bus 40), ocupación objetivo de 0,85, 16 horas de operación, media hora en terminal por trayecto y tiempos de viaje de 0,5 a 3 horas según el par. La red usada para planear es la de menor MASE de validación (la GRU, 0,953 frente a 1,046 del MLP) y la referencia, Holt-Winters.

**1. Dimensionamiento de flota.** Para un par de municipios y un día, con $s\in\{\text{ida},\text{vuelta}\}$:

$$D_s=\left\lceil\frac{\hat y_s}{C_s\,\rho}\right\rceil,\qquad v=\left\lfloor\frac{H}{2\,(t_{\text{viaje}}+t_{\text{terminal}})}\right\rfloor,\qquad N=\left\lceil\frac{\max(D_{\text{ida}},D_{\text{vuelta}})}{v}\right\rceil .$$

$D_s$ son los despachos: la demanda dividida por las sillas que se planea ocupar, donde $C_s$ es la capacidad media de un despacho (promedio de las sillas por clase ponderado por los despachos observados en la ruta) y $\rho$ la ocupación objetivo, que deja holgura. $v$ son las vueltas completas que un vehículo alcanza en las $H$ horas de operación. $N$ son los vehículos: cada vuelta atiende un despacho en cada sentido, así que manda el sentido con más despachos. La Tabla 4 y la Figura 12 muestran el resultado para los 30 días pronosticados desde el 1 de marzo de 2026, dimensionando con el P90.

| Par | Despachos por día | Vehículos (media) | Vehículos (máx.) | Conductores (media) | Conductores (máx.) |
|---|---|---|---|---|---|
| Bogotá ↔ Villavicencio | 201 | 65 | 109 | 118 | 184 |
| Armenia ↔ Pereira | 203 | 27 | 39 | 52 | 74 |
| Pasto ↔ Ipiales | 323 | 58 | 79 | 136 | 170 |
| Duitama ↔ Sogamoso | 217 | 16 | 19 | 37 | 44 |
| Bogotá ↔ Girardot | 112 | 35 | 116 | 66 | 172 |

*Tabla 4. Despachos, flota y conductores requeridos por par en los 30 días pronosticados. Fuente: elaboración propia.*

![Figura 12](../modulo1_demanda/figures/m1_flota_conductores.png)
*Figura 12. Flota y conductores requeridos por día durante los 30 días pronosticados. Fuente: elaboración propia.*

Si la demanda resulta un 10 % mayor o menor, la flota total cambia +9,8 % y −10,0 %: la relación es casi proporcional (Figura 13). Entre los parámetros, capacidad y ocupación objetivo tienen el mismo efecto que la demanda con signo contrario (+10,8 % de flota al bajar 10 %, −9,0 % al subir). El más delicado es el número de vueltas, que depende de las horas de operación y del tiempo de viaje a través de una función escalonada: bajar 10 % las horas de operación sube la flota 18,6 %, y subir 10 % el tiempo de viaje la sube 15,3 %, mientras que los cambios en sentido contrario no la reducen. Un error pequeño en el tiempo de ciclo puede costar una vuelta completa por vehículo.

![Figura 13](../modulo1_demanda/figures/m1_sensibilidad_flota.png)
*Figura 13. Sensibilidad de la flota a la demanda y a los parámetros operativos (±10 %). Fuente: elaboración propia.*

**2. Conductores.** Las horas de conducción y terminal del día se convierten en turnos y se ajustan por la jornada semanal y el ausentismo:

$$\text{Conductores}=\left\lceil\frac{(D_{\text{ida}}+D_{\text{vuelta}})\,(t_{\text{viaje}}+t_{\text{terminal}})}{J_d}\cdot\frac{7\,J_d}{J_s}\cdot\frac{1}{1-a}\right\rceil .$$

Usamos una jornada diaria $J_d$ de 8 horas (supuesto de programación de turnos), un ausentismo $a$ de 5 % (supuesto) y la jornada semanal máxima $J_s$ de la Ley 2101 de 2021 (Congreso de Colombia, 2021), que reduce de forma gradual la jornada hasta 42 horas. Tomamos 44 horas para el periodo pronosticado (marzo de 2026); con 42 horas, los conductores requeridos aumentan cerca de 5 %. El factor $7J_d/J_s$ refleja que la ruta opera los siete días y cada conductor no puede trabajar todos. La Resolución 315 de 2013 (Ministerio de Transporte, 2013) exige un segundo conductor cuando el recorrido supera 8 horas, lo que no ocurre en ninguna de estas rutas. Queda pendiente citar el artículo del Código Sustantivo del Trabajo sobre la jornada diaria y verificar en el texto oficial las fechas de cada escalón de la Ley 2101.

**3. Valor del pronóstico.** Para cada uno de los 155 planes de 30 días de la prueba dimensionamos con el pronóstico puntual y con el P90 y contamos los pasajeros sin atender (demanda real mayor que las sillas despachadas) y los vehículos-día sobrantes (Tabla 5).

| Modelo | Dimensionado con | Pasajeros sin atender por plan | % de la demanda | Vehículos-día sobrantes por plan | Costo por plan (millones de pesos) |
|---|---|---|---|---|---|
| GRU | puntual | 5.715 | 1,16 % | 734 | 465 |
| GRU | P90 | 760 | 0,15 % | 1.615 | 669 |
| Holt-Winters | puntual | 20.243 | 4,09 % | 580 | 839 |
| Holt-Winters | P90 | 3.573 | 0,72 % | 1.497 | 706 |

*Tabla 5. Pasajeros sin atender y vehículos-día sobrantes en la prueba según el modelo y el criterio de dimensionamiento. Costos con los supuestos de 30.000 pesos por pasajero sin atender y 400.000 por vehículo-día sobrante. Fuente: elaboración propia.*

La decisión entre puntual y P90 depende del costo relativo. Con la GRU, pasar al P90 evita 5,6 pasajeros sin atender por cada vehículo-día adicional que sobra; con Holt-Winters, 18,2. Conviene el P90 solo si un vehículo-día ocioso cuesta menos que esa cantidad de pasajeros perdidos. Con los costos supuestos (un vehículo-día equivale a 13,3 pasajeros) conviene el puntual con la GRU y el P90 con Holt-Winters, y la mejor opción con la red (465 millones por plan) cuesta 34 % menos que la mejor con la referencia (706 millones). La Figura 14 muestra cómo cambia el orden según esa relación de costos. En términos operativos la red sí justifica su complejidad: con el pronóstico puntual deja sin atender el 1,2 % de la demanda frente al 4,1 % de Holt-Winters, y se entrena en dos minutos.

![Figura 14](../modulo1_demanda/figures/m1_valor_pronostico.png)
*Figura 14. Costo operativo por plan según el costo relativo de un vehículo-día sobrante frente a un pasajero sin atender. Fuente: elaboración propia.*

**4. Temporada alta.** Comparamos el fin de año de 2023 (15 al 31 de diciembre), planeado el 1 de diciembre, con una semana sin festivos (20 al 26 de noviembre), ambos con el P90 de la GRU (Tabla 6).

| Par | Vehículos, semana normal | Vehículos, temporada alta | Adicionales | Vehículos que habría exigido la demanda real | Conductores adicionales | Días sobre el máximo normal |
|---|---|---|---|---|---|---|
| Bogotá ↔ Villavicencio | 81 | 173 | 92 | 100 | 143 | 16 |
| Armenia ↔ Pereira | 34 | 52 | 18 | 41 | 34 | 12 |
| Pasto ↔ Ipiales | 70 | 82 | 12 | 64 | 16 | 13 |
| Duitama ↔ Sogamoso | 19 | 23 | 4 | 22 | 8 | 10 |
| Bogotá ↔ Girardot | 37 | 227 | 190 | 172 | 244 | 17 |

*Tabla 6. Flota y conductores máximos en temporada alta frente a una semana normal. Fuente: elaboración propia.*

El pico se concentra en las rutas turísticas desde Bogotá: Girardot pasa de 37 a más de 170 vehículos y Villavicencio supera el máximo normal durante 16 días. El P90 de la red cubrió la demanda real en los cinco pares, con margen amplio en Villavicencio (173 planeados frente a 100 necesarios). Para una necesidad que multiplica la flota por cinco durante dos semanas y media al año no recomendamos flota propia, que quedaría ociosa el resto del tiempo: recomendamos **convenios con otras empresas y vehículos arrendados** para Girardot y Villavicencio, pactados con anticipación porque todas las empresas tienen el pico en las mismas fechas. En los otros tres pares el aumento (4 a 18 vehículos) puede cubrirse reasignando flota y con horas adicionales.

### 3.10 Limitaciones

- **Solo se registra el abordaje en la terminal de origen.** Los pasajeros que suben en la vía no aparecen, así que la demanda real del recorrido es mayor que la pronosticada y la ocupación objetivo debe dejar ese margen. La empresa puede estimarlo con conteos a bordo.
- **El sentido de regreso es otra serie.** Lo incorporamos en el cálculo de vueltas: la flota del par se dimensiona con el sentido de más despachos. Queda sin modelar el desfase horario entre sentidos (por ejemplo, salidas el viernes y regresos el lunes festivo), que puede obligar a reposicionar vehículos vacíos.
- **La demanda observada está limitada por la oferta.** Si no hubo sillas, el pasajero no quedó registrado, de modo que los picos históricos están recortados y el pronóstico hereda ese techo. Dimensionar con el P90 lo mitiga solo en parte; para corregirlo harían falta datos de ventas rechazadas o de ocupación por despacho.
- **Los parámetros operativos son supuestos** y los resultados de flota cambian con ellos, como muestra el análisis de sensibilidad.
- **Los pronósticos de la aplicación corresponden al último origen con datos completos** (1 de marzo de 2026). La fuente no tiene datos suficientes después de marzo de 2026.

## 4. Módulo 2: clasificación de conducción distractiva

### 4.1 Caso de uso

Una cámara fija en la cabina toma una imagen del conductor cada pocos segundos y un computador embebido la clasifica. Si la probabilidad de distracción supera un umbral durante varias imágenes seguidas, suena un aviso en la cabina; los eventos repetidos llegan al centro de control para retroalimentación posterior. Las restricciones son las del vehículo: cómputo limitado y sin GPU, sin conexión garantizada (la inferencia es local) y latencia de menos de un segundo. Por eso elegimos redes livianas, que clasifican una imagen en pocos milisegundos en una CPU de portátil.

### 4.2 Datos

Usamos el *Multi-Class Driver Behavior Image Dataset* (Afridi et al., 2024), descrito por Afridi et al. (2025). Según el artículo, se fotografió a 178 conductores de carros particulares y buses durante 30 días en Savar y Ashulia (Bangladesh) con un iPhone 11 y un Motorola Edge 50 Fusion, y el aumento de datos se aplicó durante el entrenamiento de los autores, no antes de publicar. El archivo contiene 7.276 imágenes válidas (10 archivos vacíos se excluyeron) en cinco clases (Tabla 7).

| Clase | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
| Conducción segura | 1.154 | 259 | 266 | 1.679 |
| Giro | 932 | 200 | 207 | 1.339 |
| Escribir en el teléfono | 1.073 | 258 | 230 | 1.561 |
| Hablar por teléfono | 1.037 | 244 | 232 | 1.513 |
| Otros comportamientos riesgosos | 822 | 176 | 186 | 1.184 |
| **Total** | **5.018** | **1.137** | **1.121** | **7.276** |

*Tabla 7. Imágenes por clase y partición. Fuente: elaboración propia a partir de Afridi et al. (2024).*

Las clases están razonablemente balanceadas (Figura 15) y la Figura 16 muestra ejemplos de cada una. Encontramos cuatro discrepancias entre el artículo y los archivos, que documentamos porque condicionan las conclusiones:

1. El artículo declara una resolución uniforme de 400×600 píxeles. En el archivo, 6.629 imágenes (91,1 %) son de 640×480 y hay 32 resoluciones distintas, hasta 3.072×4.096.
2. Solo 436 imágenes conservan metadatos EXIF de los dos teléfonos citados; las 6.840 restantes no traen metadatos de cámara.
3. Hay 200 imágenes PNG que el artículo no menciona, y los conteos de dos clases difieren en 4 y 6 imágenes.
4. En las imágenes de 640×480 que revisamos, el vehículo tiene el volante a la izquierda y la foto se toma desde el puesto del copiloto, mientras que en Bangladesh se conduce con el volante a la derecha. Es una observación visual sobre una muestra pequeña y no la verificamos de forma sistemática, pero sugiere que parte del conjunto podría provenir de otra fuente.

![Figura 15](../modulo2_conduccion/figures/m2_distribucion_clases.png)
*Figura 15. Distribución de imágenes por clase. Fuente: elaboración propia.*

![Figura 16](../modulo2_conduccion/figures/m2_ejemplos_clases.png)
*Figura 16. Ejemplos representativos de cada clase. Fuente: imágenes de Afridi et al. (2024).*

**Hipótesis sobre las clases difíciles.** Antes de modelar esperábamos que «otros» fuera la clase más difícil, por ser heterogénea (beber, voltear, somnolencia), que beber se confundiera con hablar por teléfono (mano cerca de la cara) y que escribir se confundiera con conducción segura cuando el teléfono queda bajo o tapado. La Sección 4.6 contrasta estas hipótesis con los errores del modelo.

### 4.3 Partición sin fuga de información

El hallazgo central del análisis descriptivo es que el conjunto está formado por fotogramas casi consecutivos de las mismas sesiones. Con una partición aleatoria por imagen (80/10/10), 1.225 de las 1.455 imágenes de validación y prueba (84 %) tendrían un casi duplicado en entrenamiento según el hash perceptual, y el modelo sería evaluado sobre imágenes que prácticamente memorizó.

Para evitarlo agrupamos las imágenes y asignamos **grupos completos** a una sola partición. Dos imágenes quedan en el mismo grupo si cumplen cualquiera de estas condiciones: mismo hash SHA-256; distancia de Hamming entre hashes perceptuales (pHash de 64 bits) menor o igual que 4, incluida la versión en espejo; similitud coseno de *embeddings* de una ResNet-18 mayor o igual que 0,95; o fecha EXIF a 2 segundos o menos. Los grupos que superan el 15 % del conjunto van completos a entrenamiento (hay uno encadenado de 3.015 imágenes). Los umbrales se eligieron como la combinación más protectora que aún dejaba particiones utilizables.

La verificación (Figura 18) recorre todos los pares de imágenes de particiones distintas: hay **0 pares** con hash idéntico, pHash dentro del umbral, coseno sobre el umbral o fecha EXIF cercana; la distancia de Hamming mínima entre particiones es 6 y el coseno máximo, 0,9499. Queda una limitación: el conjunto no trae identificador de conductor, así que un mismo conductor puede aparecer en otra sesión en particiones distintas. La Figura 17 muestra el balance resultante.

![Figura 17](../modulo2_conduccion/figures/m2_distribucion_particiones.png)
*Figura 17. Distribución de clases por partición. Fuente: elaboración propia.*

![Figura 18](../modulo2_conduccion/figures/m2_verificacion_fuga.png)
*Figura 18. Verificación de fuga: pares casi duplicados entre particiones con la partición por grupos y con una aleatoria por imagen. Fuente: elaboración propia.*

También verificamos que no hubiera un atajo por metadatos: una regresión logística que solo ve resolución, formato, brillo y nitidez obtiene F1 macro 0,24 en prueba, frente a 0,20 del azar. El atajo existe pero es débil.

### 4.4 Modelos

- **Referencia.** Regresión logística multinomial sobre las 576 características de una MobileNetV3-Small (Howard et al., 2019) preentrenada en ImageNet (Deng et al., 2009) y congelada, con imágenes de 160 px y la constante de regularización $C$ elegida en validación entre siete valores (2.885 parámetros entrenables).
- **Red convolucional desde cero.** Etapas de convolución 3×3, normalización por lotes, ReLU y *max-pooling*, seguidas de promedio global, dropout y una capa lineal, con entrada de 128 px. El número de etapas, los canales, el dropout y el aumento de datos se eligieron en la búsqueda.
- **Ajuste fino.** La misma MobileNetV3-Small, descongelando entre 0 y 3 de sus bloques finales, con tasas de aprendizaje distintas para la base y la cabeza. Elegimos la variante Small por el caso de uso: es la más liviana de las que medimos (2 ms por imagen en CPU) y cabe en un computador embebido. Para abaratar el entrenamiento, las activaciones de los bloques que nunca se descongelan se calculan una sola vez y solo se entrenan los bloques finales sobre ellas; el modelo resultante es idéntico al completo en inferencia, a cambio de no usar aumento de datos sobre la imagen en el ajuste fino.

Las dos redes usan AdamW, programación coseno con una época de calentamiento y parada temprana por F1 macro de validación. La imagen se reduce con *letterbox* (se conserva la proporción y se rellena) para no recortar el teléfono cuando está cerca del borde.

**Fundamentación.** La convolución de una entrada $X$ con un filtro $K$ de tamaño $k\times k$ produce $Y_{c}(i,j)=b_c+\sum_{c'}\sum_{u,v}K_{c,c'}(u,v)\,X_{c'}(i+u,j+v)$; el *max-pooling* toma el máximo de cada ventana 2×2 y el promedio global reduce cada mapa a su media. La salida usa softmax, y la pérdida se deriva de la verosimilitud multinomial: si $y_i$ es la clase de la imagen $i$ y $p_{ik}$ la probabilidad predicha,

$$\mathcal{L}(\theta)=\prod_i\prod_k p_{ik}^{\,\mathbb{1}[y_i=k]}\ \Rightarrow\ -\log\mathcal{L}=-\sum_i \log p_{i,y_i},$$

que es la entropía cruzada. Su gradiente respecto de los logits es $p_{ik}-\mathbb{1}[y_i=k]$. En el ajuste fino los parámetros se dividen en $\theta=(\theta_{\text{cong}},\theta_{\text{base}},\theta_{\text{cab}})$: los primeros no se actualizan y los otros dos usan tasas distintas, $\eta_{\text{base}}<\eta_{\text{cab}}$, para no destruir lo aprendido en ImageNet. El aumento de la red convolucional aplica a cada imagen una transformación afín aleatoria (rotación, escala de 0,9 a 1,1 y traslación de ±5 %), cambios de brillo (±25 %), contraste (±25 %) y saturación (±15 %) y, opcionalmente, el borrado de un rectángulo. No volteamos horizontalmente, porque cambia el lado del volante y la mano del teléfono.

**Métricas.** Para la clase $k$: precisión $=TP_k/(TP_k+FP_k)$, sensibilidad $=TP_k/(TP_k+FN_k)$, $F1_k$ su media armónica; el F1 macro promedia los $F1_k$ sin ponderar y la exactitud es la fracción de aciertos.

### 4.5 Búsqueda de hiperparámetros y comparación justa

Los tres modelos usan el mismo preprocesamiento y las mismas particiones. Para cada red hicimos una búsqueda aleatoria en la que la configuración 0 es la de partida y las demás se muestrean del espacio; cada configuración se entrena con un máximo de 8 épocas y se compara por F1 macro de validación (Figura 19). En la red convolucional se buscaron la tasa de aprendizaje, el dropout, el número y ancho de las etapas, el decaimiento de pesos, el tamaño de lote, el suavizado de etiquetas, la rotación y el borrado aleatorio. En el ajuste fino, el número de bloques descongelados, las dos tasas de aprendizaje, el dropout, el decaimiento de pesos, el suavizado de etiquetas y el tamaño de lote.

![Figura 19](../modulo2_conduccion/figures/m2_busqueda.png)
*Figura 19. F1 macro de validación de las configuraciones probadas en la búsqueda de cada red. Fuente: elaboración propia.*

La búsqueda de la red convolucional probó 4 configuraciones en 724 s y eligió la número 0 (la configuración de partida), con F1 de validación de 0,696: etapas de 16, 32, 64, 128, 256 canales, dropout de 0,3, tasa de aprendizaje de 0,001, decaimiento de pesos de 0,0001, lotes de 32, sin suavizado de etiquetas, rotación de ±8° y sin borrado aleatorio (394.389 parámetros). La del ajuste fino probó 16 configuraciones en 652 s y eligió la número 7, con F1 de validación de 0,685: 3 bloques descongelados, tasas de aprendizaje de 0,00022 en la base y 0,0019 en la cabeza, dropout de 0,2, decaimiento de pesos de 0,00066, lotes de 32 y sin suavizado de etiquetas (647.525 parámetros entrenables). Las corridas finales usan hasta 8 épocas en la red convolucional y 10 en el ajuste fino.

Con la configuración final de cada red entrenamos 30 semillas. El modelo que se guarda y se despliega es el de la semilla con la **mediana** del F1 de validación, no el mejor, para no dar una imagen optimista. La Tabla 8 reúne desempeño, variabilidad, complejidad y presupuesto, y la Figura 20 muestra la dispersión entre semillas.

| Modelo | Exactitud | F1 macro | F1 mejor / peor semilla | Parámetros entrenables | Configuraciones probadas | Tiempo de búsqueda | Tiempo por corrida |
|---|---|---|---|---|---|---|---|
| Azar estratificado | 0,206 | 0,202 | — | — | — | — | — |
| Regresión logística (referencia) | 0,459 | 0,437 | — (determinista) | 2.885 | 7 valores de $C$ | 163 s | 163 s |
| Ajuste fino (MobileNetV3-Small) | 0,499 ± 0,029 | 0,513 ± 0,028 | 0,567 / 0,443 | 647.525 | 16 | 652 s | 86 s |
| CNN desde cero | 0,572 ± 0,058 | 0,569 ± 0,063 | 0,661 / 0,395 | 394.389 | 4 | 724 s | 118 s |

*Tabla 8. Desempeño en prueba, complejidad y presupuesto de búsqueda del Módulo 2. Las redes se reportan como media ± desviación estándar de 30 semillas. Fuente: elaboración propia.*

![Figura 20](../modulo2_conduccion/figures/m2_semillas_boxplot.png)
*Figura 20. F1 macro de prueba de las dos redes en 30 semillas, frente a la regresión logística. Fuente: elaboración propia.*

En promedio, la red convolucional desde cero obtiene el mayor F1 macro de prueba (0,569 ± 0,063), seguida de la red con ajuste fino (0,513 ± 0,028); la regresión logística queda en 0,437. La diferencia entre las dos redes (0,056) es menor que la desviación entre semillas, así que el orden entre ellas no es concluyente. Las dos redes superan a la referencia por más de una desviación estándar. Con la misma configuración, el F1 de prueba va de 0,395 a 0,661 en la red convolucional y de 0,443 a 0,567 en el ajuste fino según la semilla, de modo que una sola corrida puede dar una imagen equivocada. Las 30 semillas se entrenaron en la GPU de un portátil Apple, donde las operaciones no son deterministas bit a bit; repetir una semilla da resultados cercanos, no idénticos.

![Figura 21](../modulo2_conduccion/figures/m2_curvas_aprendizaje.png)
*Figura 21. Curvas de aprendizaje de las dos redes (semilla mediana) y época del modelo elegido por parada temprana. Fuente: elaboración propia.*

La Figura 21 muestra el problema de fondo: la pérdida de entrenamiento baja con suavidad mientras la de validación oscila o sube desde las primeras épocas. Las redes aprenden casi a la perfección las sesiones que ven y generalizan mucho peor a las que no.

**Diagnóstico de la transferencia.** Antes de aceptar que las características preentrenadas ayudaran tan poco, descartamos un error de implementación. Comprobamos que los pesos de ImageNet se cargan (las redes preentrenadas reconocen «cinturón de seguridad» con confianza de 0,60 a 0,97 en nuestras fotos), que la normalización es idéntica a la oficial y que las características coinciden con las de la ruta estándar de torchvision. También probamos bases más grandes con una rejilla amplia de $C$: con MobileNetV3-Large la logística obtiene F1 de 0,77 en entrenamiento, 0,52 en validación y 0,46 en prueba; con ResNet-18, 0,93, 0,42 y 0,47. No es un error de código: las características separan bien las sesiones vistas y generalizan mal a conductores nuevos.

### 4.6 Evaluación del modelo final

Elegimos la red con mayor F1 macro de **validación** entre los dos modelos finales: la red convolucional desde cero (394.389 parámetros entrenables, Figura 22). Sus resultados en prueba están en la Tabla 9 y la Figura 23.

![Figura 22](../modulo2_conduccion/figures/m2_arquitectura_cnn_cero.png)
*Figura 22. Arquitectura del modelo final: forma de salida y parámetros por bloque. Fuente: elaboración propia.*

| Clase | Precisión | Sensibilidad | F1 | n |
|---|---|---|---|---|
| Conducción segura | 0,515 | 0,729 | 0,603 | 266 |
| Giro | 0,514 | 0,357 | 0,422 | 207 |
| Escribir en el teléfono | 0,793 | 0,817 | 0,805 | 230 |
| Hablar por teléfono | 0,870 | 0,634 | 0,733 | 232 |
| Otros | 0,371 | 0,387 | 0,379 | 186 |

*Tabla 9. Métricas por clase en prueba del modelo final (exactitud 0,602; F1 macro 0,588). Fuente: elaboración propia.*

![Figura 23](../modulo2_conduccion/figures/m2_matriz_confusion.png)
*Figura 23. Matriz de confusión del modelo final en el conjunto de prueba. Fuente: elaboración propia.*

La clase mejor reconocida es «escribir en el teléfono» (F1 de 0,805) y la más débil, «otros» (F1 de 0,379). En las dos clases de uso del teléfono la precisión es de 0,79 y 0,87 y la sensibilidad, de 0,82 y 0,63.

**Interpretabilidad.** Usamos Grad-CAM (Selvaraju et al., 2017): para la clase $c$ y los mapas de activación $A^k$ de la última etapa convolucional, $\alpha_k^c=\frac{1}{Z}\sum_{i,j}\partial y^c/\partial A^k_{ij}$ y el mapa es $\text{ReLU}(\sum_k\alpha_k^cA^k)$. Lo elegimos porque no requiere modificar ni reentrenar la red y localiza la evidencia de una clase concreta. Las Figuras 24 y 25 muestran 10 aciertos y 10 errores.

![Figura 24](../modulo2_conduccion/figures/m2_gradcam_aciertos.png)
*Figura 24. Diez imágenes de prueba bien clasificadas (dos por clase) y su mapa Grad-CAM. Fuente: elaboración propia.*

![Figura 25](../modulo2_conduccion/figures/m2_gradcam_errores.png)
*Figura 25. Diez imágenes de prueba mal clasificadas (los dos errores más confiados de cada clase real) y su mapa Grad-CAM. Fuente: elaboración propia.*

En los aciertos el modelo se apoya en el conductor: manos, volante, brazos y torso, y la zona de la cabeza y la mano cuando habla por teléfono. No se apoya en el fondo del vehículo. Los errores tienen explicaciones reconocibles:

- **Conducción segura → escribir** (dos casos): la conductora lleva las dos manos al volante y el mapa se concentra en la parte baja del volante y el regazo, que es donde suele estar el teléfono cuando se escribe. El modelo asocia esa zona con la clase y no distingue si hay un teléfono.
- **Giro → «otros»** (dos casos): el conductor está inclinado o mira hacia un lado y el mapa cubre el torso. Es la confusión más frecuente del modelo: 90 de los 207 giros de prueba se clasifican como «otros», porque girar el cuerpo se parece a voltear o alcanzar un objeto.
- **Escribir → conducción segura** (dos casos): en uno el teléfono es pequeño y queda junto al volante; el otro es una foto vertical tomada de frente, un ángulo distinto al de casi todo el entrenamiento.
- **Hablar → escribir** (dos casos): el teléfono está en el oído del lado opuesto a la cámara y casi no se ve; el mapa se va a las manos y el volante.
- **«Otros» → conducción segura o escribir** (dos casos): en uno el conductor voltea riendo con las manos en el volante, y en el otro bebe de un vaso.

De las tres hipótesis de la Sección 4.2 se cumplieron dos: «otros» es la clase más débil, y escribir y conducción segura se confunden en ambos sentidos. La tercera no: beber casi nunca se confunde con hablar por teléfono (4 de 186 imágenes de «otros»). «Otros» se confunde sobre todo con conducción segura (79) y con giro (28).

### 4.7 Preguntas de negocio

**1. Política de alertas.** Agrupamos *con alerta* escribir, hablar y «otros», porque en las tres el conductor aparta una mano o la vista de forma sostenida; y *sin alerta* conducción segura y giro, que es una maniobra normal. La alerta se dispara cuando $P(\text{alerta})=P(\text{escribir})+P(\text{hablar})+P(\text{otros})$ supera un umbral. La Tabla 10 y la Figura 26 muestran los errores por cada 1.000 imágenes de prueba (el 57,8 % son de clases con alerta).

| Umbral | Falsas alarmas por 1.000 | Distracciones no detectadas por 1.000 | Sensibilidad | Precisión |
|---|---|---|---|---|
| 0,05 | 360 | 0 | 1,000 | 0,616 |
| 0,10 | 327 | 7 | 0,988 | 0,636 |
| 0,20 | 292 | 20 | 0,966 | 0,657 |
| **0,30** | **246** | **55** | **0,904** | **0,680** |
| 0,50 | 134 | 160 | 0,724 | 0,758 |
| 0,70 | 87 | 196 | 0,660 | 0,815 |
| 0,90 | 26 | 230 | 0,602 | 0,931 |

*Tabla 10. Errores de la alerta según el umbral en el conjunto de prueba. Fuente: elaboración propia.*

![Figura 26](../modulo2_conduccion/figures/m2_alertas_umbral.png)
*Figura 26. Falsas alarmas y distracciones no detectadas por cada 1.000 imágenes según el umbral de alerta. Fuente: elaboración propia.*

El umbral depende del costo relativo de cada error. Suponiendo que una distracción no detectada cuesta cinco veces una falsa alarma, el umbral de menor costo en **validación** es 0,30, que en prueba deja 55 distracciones sin detectar y 246 falsas alarmas por cada 1.000 imágenes. Con esas cifras no recomendamos una alerta sonora por imagen, porque los conductores terminarían ignorándola. Recomendamos exigir varias imágenes consecutivas sobre el umbral antes de avisar y usar el sistema para retroalimentación, no para sanciones automáticas.

**2. Generalización.** Esperamos que el desempeño **baje** en una flota colombiana, por tres razones: el modelo ya pierde mucha exactitud entre entrenamiento y prueba, es decir, al pasar a sesiones no vistas del mismo conjunto; las cabinas de buses intermunicipales, la posición de la cámara y la iluminación (noche, túneles, contraluz) difieren; y el origen de parte de las imágenes es incierto (Sección 4.2). Antes de implementar proponemos: (a) un piloto en pocos vehículos para recolectar y etiquetar imágenes propias con consentimiento de los conductores; (b) evaluar con partición **por conductor**; (c) medir falsas alarmas por hora de conducción, que es lo que percibe el conductor; y (d) reajustar el modelo con esos datos y repetir la medición.

**3. Medidas preventivas.** El uso del teléfono suma el 42 % de las imágenes, así que las medidas de mayor efecto apuntan ahí: soporte fijo y manos libres obligatorios, bloqueo de notificaciones durante la marcha y pausas programadas para llamadas. Como «otros» (beber, voltear, somnolencia) es una clase heterogénea y difícil de detectar, esos riesgos no deben dejarse a la cámara: requieren pausas activas, hidratación en las paradas y control de jornada y descanso.

## 5. Módulo 3: recomendación de destinos de viaje

### 5.1 Caso de uso

La recomendación se muestra en la aplicación o el sitio web de la empresa cuando el cliente consulta la nueva línea de turismo, y en campañas de correo. Se muestran $K=5$ destinos (evaluamos hasta $K=20$). En ese momento se conocen el historial del cliente, si existe, y los datos de su perfil: preferencias declaradas, género y composición del grupo de viaje.

### 5.2 Datos

Usamos el *Travel Recommendation Dataset* (Mehra, s. f.). Tras unir reseñas e historial de visitas y eliminar pares usuario–destino repetidos quedan 999 usuarios, 1.000 destinos y 1.998 interacciones, con calificaciones de 1 a 5. La densidad de la matriz usuario–destino es 0,20 %. De los usuarios hay preferencias, género y número de adultos y niños; de los destinos, tipo, estado, popularidad y mejor época para visitar.

**Los datos son sintéticos**, y esto condiciona todo lo que sigue. La evidencia es directa: los correos son de plantilla (`@example.com`), los nombres se repiten, las reseñas son frases cortas repetidas, los 1.000 destinos corresponden a solo **5 nombres distintos** repetidos 200 veces cada uno y hay únicamente 3 combinaciones de preferencias. La distribución de interacciones es casi uniforme en lugar de seguir una cola larga pronunciada (Figura 27): el 10 % de destinos más populares concentra apenas el 20,8 % de las interacciones. El 94 % de los usuarios tiene menos de 5 interacciones y 252 tienen una sola.

![Figura 27](../modulo3_recomendacion/figures/m3_cola_larga_interacciones.png)
*Figura 27. Distribución de interacciones por destino y por usuario. Fuente: elaboración propia a partir de Mehra (s. f.).*

**Hipótesis.** Esperábamos que las preferencias declaradas explicaran el tipo de destino visitado (quien prefiere playas visita destinos de playa). No encontramos evidencia de ello: los modelos que usan esas variables no superan al azar (Sección 5.5).

### 5.3 Partición

Usamos *leave-one-out* por usuario sobre las interacciones relevantes (calificación mayor o igual que 3): para usuarios con tres o más, la última va a prueba, la penúltima a validación y el resto a entrenamiento; con dos, la segunda va a prueba; con una o ninguna, todo queda en entrenamiento. Resultan 1.560 interacciones de entrenamiento, 114 de validación y 324 de prueba, y ninguna interacción de prueba se usa para entrenar. Una salvedad: solo el historial de visitas trae fecha; las reseñas no, y las ubicamos antes del historial por convención, así que el orden «temporal» es parcialmente un supuesto. Las variables derivadas (popularidad y calificación media en entrenamiento) se calculan solo con el conjunto de entrenamiento.

### 5.4 Modelos

- **Popularidad:** el mismo ranking para todos, combinando la frecuencia en entrenamiento (70 %) y la popularidad del catálogo (30 %).
- **Filtrado colaborativo:** factorización de matrices por SVD truncada con 16 factores sobre la matriz centrada por usuario (Koren et al., 2009), $\hat r_{ui}=\mu_u+\mathbf{p}_u^\top\mathbf{q}_i$.
- **Red neuronal híbrida de dos torres:** inspirada en el filtrado colaborativo neuronal (He et al., 2017). La torre de usuario combina un *embedding* de identidad $\mathbf{e}_u\in\mathbb{R}^d$ con una proyección de sus variables de contenido; la de destino hace lo mismo con tipo, estado, época y popularidad. Las representaciones se fusionan como $[\mathbf{h}_u,\mathbf{h}_i,\mathbf{h}_u\odot\mathbf{h}_i]$ y pasan por un perceptrón con normalización por capa, ReLU y dropout hasta $\hat y_{ui}=\sigma(f(\mathbf{h}_u,\mathbf{h}_i))$ (Figura 28).

![Figura 28](../modulo3_recomendacion/figures/m3_arquitectura_red.png)
*Figura 28. Arquitectura del recomendador neuronal híbrido. Fuente: elaboración propia.*

**Pérdida.** Modelamos cada interacción como una variable de Bernoulli, $y_{ui}\sim\text{Bernoulli}(\hat y_{ui})$. Como solo se observan positivos, por cada uno se muestrean 4 destinos no visitados como negativos. La log-verosimilitud negativa es la entropía cruzada binaria:

$$L=-\sum_{(u,i)\in\mathcal{D}^+}\log\hat y_{ui}-\sum_{(u,j)\in\mathcal{D}^-}\log(1-\hat y_{uj}) .$$

**Justificación de las decisiones.** La dimensión de los *embeddings* se buscó entre 8 y 32 y ganó la menor (8): con 1,6 interacciones de entrenamiento por usuario no hay señal para estimar más dimensiones. Cuatro negativos por positivo es un compromiso habitual entre costo y señal, y la búsqueda no mostró ventaja con 2 o 6. Durante el entrenamiento se anula al azar el *embedding* de identidad para que la red aprenda a recomendar solo con el contenido, lo que permite atender usuarios nuevos.

**Métricas.** Para un usuario con relevantes $R_u$ y lista recomendada de tamaño $K$: $\text{Precision@}K=|R_u\cap\text{top}_K|/K$, $\text{Recall@}K=|R_u\cap\text{top}_K|/|R_u|$ y $\text{NDCG@}K=\text{DCG@}K/\text{IDCG@}K$ con $\text{DCG@}K=\sum_{k=1}^{K}\text{rel}_k/\log_2(k+1)$ (Järvelin y Kekäläinen, 2002). La cobertura es la fracción del catálogo que aparece en alguna lista, y la concentración se mide con el índice de Gini de las apariciones por destino.

### 5.5 Resultados

La búsqueda aleatoria probó 20 configuraciones de la red en 153 s (Figura 30); las referencias se ajustaron una vez. La configuración final (dimensión 8, capas de 128 y 64 unidades, dropout de 0,2) tiene 28.449 parámetros, frente a 1.000 de popularidad y 32.000 de la factorización. La Figura 29 muestra sus curvas de aprendizaje.

![Figura 29](../modulo3_recomendacion/figures/m3_curvas_aprendizaje.png)
*Figura 29. Curvas de aprendizaje de la red y época de parada temprana. Fuente: elaboración propia.*

![Figura 30](../modulo3_recomendacion/figures/m3_busqueda_hiperparametros.png)
*Figura 30. Desempeño en validación de las 20 configuraciones probadas. Fuente: elaboración propia.*

| Modelo | Precision@10 | Recall@10 | NDCG@10 | Cobertura@10 | Gini@10 | Aciertos (de 324) |
|---|---|---|---|---|---|---|
| Azar (esperado) | 0,0010 | 0,0100 | — | — | — | 3,2 |
| Popularidad | 0,0012 | 0,0123 | 0,0063 | 1,1 % | 0,990 | 4 |
| Filtrado colaborativo (SVD) | 0,0006 | 0,0062 | 0,0020 | 23,1 % | 0,929 | 2 |
| Red neuronal (modelo desplegado) | 0,0015 | 0,0154 | 0,0070 | 19,3 % | 0,955 | 5 |
| Red neuronal (media ± desv. est., 30 semillas) | 0,0012 ± 0,0006 | 0,0116 ± 0,0063 | 0,0057 ± 0,0030 | 11,9 % ± 4,8 % | — | 3,8 |

*Tabla 11. Desempeño en prueba del Módulo 3 (324 usuarios, catálogo de 1.000 destinos). Fuente: elaboración propia.*

La lectura honesta de la Tabla 11 es que **ningún modelo se distingue del azar**. Con un relevante por usuario y 1.000 destinos, recomendar 10 al azar acierta en promedio 3,2 de los 324 usuarios; popularidad acierta 4, la red desplegada 5 y la red promedia 3,8 en 30 semillas, con un rango de 0 a 11 aciertos (NDCG@10 de 0 a 0,0154). La desviación entre semillas es mayor que cualquier diferencia entre modelos (Figura 31), y lo mismo ocurre para todo $K$ (Figura 32).

![Figura 31](../modulo3_recomendacion/figures/m3_semillas_boxplot.png)
*Figura 31. NDCG@10 de la red en 30 semillas frente a los modelos de referencia. Fuente: elaboración propia.*

![Figura 32](../modulo3_recomendacion/figures/m3_metricas_por_k.png)
*Figura 32. Precision, Recall y NDCG en función de K para cada modelo. Fuente: elaboración propia.*

Lo único que diferencia con claridad a los modelos es la cobertura: popularidad recomienda los mismos 11 destinos a todos y la red reparte sobre el 19 % del catálogo (Figura 33).

![Figura 33](../modulo3_recomendacion/figures/m3_cobertura_concentracion.png)
*Figura 33. Cobertura del catálogo y concentración de las recomendaciones según K. Fuente: elaboración propia.*

**Usuarios con pocas y muchas interacciones.** Con menos de 5 interacciones de entrenamiento (318 usuarios), el NDCG@10 es 0,0071 para la red, 0,0044 para popularidad y 0,0020 para SVD. Con 5 o más solo hay 6 usuarios; popularidad acierta en 2 de ellos y los otros modelos en ninguno. Ninguna de las dos comparaciones es concluyente con esos tamaños.

**Cinco perfiles.** La Tabla 12 muestra las recomendaciones para cinco usuarios distintos, mostrando cada nombre de destino una sola vez.

| Usuario | Preferencias | Grupo | Historial (entrenamiento) | Recomendados, en orden |
|---|---|---|---|---|
| 454 | Beaches, Historical | 2 adultos | Goa Beaches, Kerala Backwaters, Taj Mahal, Leh Ladakh (×2) | Goa Beaches, Kerala Backwaters, Taj Mahal, Jaipur City, Leh Ladakh |
| 234 | City, Historical | 1 adulto | Goa Beaches (×2), Taj Mahal, Kerala Backwaters, Leh Ladakh | Goa Beaches, Kerala Backwaters, Jaipur City, Leh Ladakh, Taj Mahal |
| 20 | Nature, Adventure | 2 adultos | Jaipur City, Kerala Backwaters (×2), Taj Mahal (×2) | Goa Beaches, Kerala Backwaters, Jaipur City, Leh Ladakh, Taj Mahal |
| 994 | Beaches, Historical | 1 adulto, 2 niños | Goa Beaches | Jaipur City, Goa Beaches, Kerala Backwaters, Taj Mahal, Leh Ladakh |
| 999 | City, Historical | 2 adultos, 2 niños | Leh Ladakh | Goa Beaches, Kerala Backwaters, Jaipur City, Leh Ladakh, Taj Mahal |

*Tabla 12. Recomendaciones para cinco usuarios con perfiles distintos. Fuente: elaboración propia.*

Las recomendaciones **no tienen mucho sentido como personalización**: el orden es casi el mismo para todos (Goa Beaches primero en cuatro de cinco) y no sigue las preferencias; al usuario 20, que prefiere naturaleza y aventura, se le sugiere primero una playa. Además, como el catálogo repite los mismos 5 nombres con identificadores distintos, el sistema «recomienda» destinos que el usuario ya visitó bajo otro identificador. Para un uso real habría que unificar el catálogo a 5 destinos, con lo cual el problema dejaría de necesitar un recomendador.

![Figura 34](../modulo3_recomendacion/figures/m3_embeddings_destinos_2d.png)
*Figura 34. Proyección t-SNE de los embeddings de los destinos, coloreados por tipo. Fuente: elaboración propia.*

La proyección t-SNE (van der Maaten y Hinton, 2008) de la Figura 34 agrupa los destinos por tipo. Esto se debe a que la representación incluye las variables de contenido del destino (el tipo entra como variable de entrada), no a que la red haya descubierto afinidades a partir de las interacciones.

### 5.6 Preguntas de negocio

**1. Usuarios nuevos.** Simulamos usuarios nuevos ocultando la identidad y el historial de los 324 usuarios de prueba y comparamos dos estrategias: popularidad global (NDCG@10 de 0,0053, 3 aciertos, cobertura de 1,0 %) y la red usando solo las variables de contenido (0,0080, 7 aciertos, cobertura de 14,8 %). La diferencia es de 4 aciertos y no es concluyente. Recomendamos popularidad para arrancar, por simple y transparente, y preguntar las preferencias en el registro para poder evaluar la segunda estrategia con datos reales.

**2. Concentración.** Sí, las recomendaciones concentran: con $K=10$ el índice de Gini es 0,99 para popularidad y 0,955 para la red, y el 10 % de destinos más recomendados recibe el 100 % y el 96 % de las apariciones. Si la empresa siguiera estas listas enviaría a casi todos sus clientes a los mismos destinos, saturaría los cupos de esos paquetes y dejaría sin demanda al resto. Para una oferta con cupos convendría limitar cuántas veces se recomienda cada destino o añadir un término de diversidad.

**3. Campaña.** Para promocionar un solo destino, el modelo señala Goa Beaches y, con un umbral de afinidad de 0,26, una audiencia de 463 usuarios (46 % de la base). Con los supuestos de la configuración (apertura de correo de 28 %, conversión base de 4 % y un factor de 2,5 por afinidad) resultan 13 conversiones esperadas. Esa cifra depende casi por completo de los supuestos: las tasas no provienen de datos de la empresa y, dado que el modelo no supera al azar, el factor de 2,5 no está respaldado. La estimación prudente es usar solo la conversión base: $463\times0{,}28\times0{,}04\approx5$ conversiones.

## 6. Discusión

### 6.1 ¿Qué aportó la red neuronal en cada módulo?

**Módulo 1.** Aportó precisión con consecuencias operativas. El MLP baja el MASE de prueba de 1,17 a 0,96 y la diferencia supera con holgura la variación entre semillas (desviación de 0,023). El costo de cómputo es bajo: 15 segundos por entrenamiento del MLP y dos minutos de la GRU, frente a 36 segundos de Holt-Winters. Se pierde interpretabilidad, porque Holt-Winters expone nivel, tendencia y estacionalidad y la red no. Para el negocio la diferencia es clara: 1,2 % de la demanda sin atender frente a 4,1 %. La elección entre MLP y GRU no es concluyente, pues cada una gana en un periodo.

**Módulo 2.** Aportó frente a la referencia, pero el nivel absoluto no alcanza para operar. En promedio de 30 semillas, la red convolucional desde cero obtiene un F1 macro de 0,569 ± 0,063 y la red con ajuste fino, de 0,513 ± 0,028, frente a 0,437 de la regresión logística, que es determinista y se ajusta en segundos. Entre semillas, la mejor red va de 0,39 a 0,66. Grad-CAM permite comprobar en qué regiones se apoya cada decisión, algo que la referencia no ofrece. Con 246 falsas alarmas por cada 1.000 imágenes en el umbral elegido, el sistema no está listo para alertar en tiempo real.

**Módulo 3.** No aportó precisión. Ningún modelo supera al azar y la variación entre semillas es mayor que la diferencia entre modelos. Lo único que la red añade es cobertura del catálogo (19 % frente a 1 % de popularidad), a cambio de 28 mil parámetros y de menos transparencia. Con estos datos, la recomendación por popularidad es la opción razonable.

### 6.2 Aprendizajes

1. **La partición decide el resultado.** En imágenes, una partición aleatoria habría dejado casi duplicados en entrenamiento para el 84 % de las imágenes evaluadas. En series, un solo rasgo mal construido (el rezago anual con su bandera de disponibilidad) hundía el modelo fuera de tiempo sin que la prueba de 2023 lo mostrara.
2. **Una segunda prueba posterior vale la pena.** El desplome del MLP solo se vio en 2025–2026.
3. **Las semillas cambian las conclusiones.** En el Módulo 3, la corrida desplegada «gana» a popularidad y la media de 30 semillas «pierde». En el Módulo 2, las 30 semillas de una misma red van de 0,39 a 0,66 de F1.
4. **Los modelos de referencia bien ajustados son difíciles de superar** cuando los datos no tienen señal (Módulo 3) y fáciles cuando la tienen y la red recibe más información (calendario futuro en el Módulo 1).
5. **Leer la fuente primaria de los datos evita errores.** El diccionario de despachos no coincide con los datos, el artículo de las imágenes declara una resolución que los archivos no tienen y los datos de recomendación son sintéticos con un catálogo de 5 destinos.
6. **El aprendizaje por transferencia no es garantía.** Con imágenes pequeñas y pocos conductores, las características de ImageNet separaron las sesiones vistas y no generalizaron.
7. **La pérdida debe corresponder a la variable**, aunque la ganancia sea modesta: Poisson frente a error cuadrático mejoró el MASE en 0,03.
8. **El pronóstico solo vale por la decisión que cambia.** Traducirlo a pasajeros sin atender y vehículos sobrantes mostró que la elección entre puntual y P90 depende del modelo y de la relación de costos, no solo del error.
9. **El presupuesto de cómputo es una decisión de diseño.** Elegir una base preentrenada liviana y calcular una sola vez las activaciones de los bloques congelados permitió repetir el ajuste fino con 30 semillas en minutos; sin esa repetición no habríamos visto cuánto varía el resultado.

## 7. Ética

**Manejo de datos.** Los tres conjuntos son públicos. Los datos de despachos están agregados por terminal, ruta y hora y no contienen información personal. Las imágenes de conductores muestran rostros de personas identificables. Las usamos solo para investigación, en la versión reducida necesaria para reproducir los resultados, y un despliegue real exigiría datos propios con consentimiento. Los datos de recomendación son sintéticos y no corresponden a personas reales.

**Privacidad de los conductores.** Una cámara en la cabina es vigilancia continua en el lugar de trabajo. Proponemos que la inferencia sea local, que no se almacenen imágenes salvo los eventos de alerta y por tiempo limitado, que los conductores conozcan el sistema, sus tasas de error y el uso de los datos, y que una alerta nunca derive por sí sola en una sanción: con 246 falsas alarmas por cada 1.000 imágenes (Tabla 10), una decisión disciplinaria automática sería injusta.

**Privacidad de los usuarios.** El recomendador usa género y composición familiar. Antes de usarlos con clientes reales habría que justificar su necesidad, pedir consentimiento y permitir recomendaciones sin perfil (la opción de popularidad).

**Sesgos de los datos.** Los despachos registran solo a quienes abordan en la terminal y la demanda observada está limitada por la oferta, así que un modelo entrenado con ellos tiende a perpetuar la subatención de rutas ya subatendidas. El conjunto de imágenes proviene de un solo contexto, con pocos conductores y origen parcialmente incierto. El desempeño puede variar según tono de piel, vestimenta (por ejemplo, velo o gafas), tipo de vehículo e iluminación, y no pudimos medirlo porque el conjunto no trae esas variables. En el recomendador, la popularidad concentra la demanda en pocos destinos y puede perjudicar a operadores turísticos pequeños.

**Riesgos de implementación.** En demanda, un pronóstico confiado y equivocado después de un cambio de nivel deja pasajeros sin transporte: la cobertura del cuantil debe vigilarse y el modelo, reentrenarse. En conducción, el riesgo es doble: la falsa confianza (creer que el sistema detecta lo que no detecta, como la somnolencia) y la fatiga de alertas. En recomendación, presentar como «personalizadas» sugerencias que no superan al azar sería engañoso para el cliente.

## 8. Uso de inteligencia artificial

### 8.1 Cómo usamos la IA

Durante el desarrollo del proyecto utilizamos herramientas de inteligencia artificial como apoyo para comprender conceptos, escribir y revisar código, ejecutar y organizar los experimentos, construir la aplicación y redactar y mejorar la presentación de los resultados. La herramienta empleada fue Claude, tanto en conversación como en forma de agente de código. Las respuestas se tomaron como sugerencias y se contrastaron con los datos, el código y las fuentes consultadas.

### 8.2 Principales prompts utilizados y su impacto

La Tabla 13 resume los principales prompts.

| Prompt | Impacto en el resultado final |
|---|---|
| "Revisa el proyecto y compáralo con el enunciado para identificar qué está hecho y qué hace falta." | Permitió identificar pendientes y aspectos por corregir antes de finalizar la entrega. |
| "Revisa este código y los resultados del modelo y sugiere cómo solucionar posibles errores." | Apoyó la revisión y depuración del código y ayudó a descartar errores de implementación. |
| "Ayúdame a organizar y ejecutar los experimentos que faltan para comparar los modelos." | Facilitó completar la búsqueda de hiperparámetros y las corridas con varias semillas. |
| "Ayúdame a interpretar estos resultados y a redactar una explicación clara para el informe." | Apoyó la interpretación y la comunicación de los resultados en el reporte y la aplicación. |

*Tabla 13. Principales prompts utilizados y su impacto. Fuente: elaboración propia.*

### 8.3 Discusión sobre el impacto de la IA en el resultado final

El uso de inteligencia artificial facilitó varias actividades del proyecto, especialmente la escritura y revisión del código, la ejecución de los experimentos, la identificación de posibles errores y la organización y redacción de la información. También permitió explorar alternativas para presentar los resultados de manera más clara y comprensible.

Sin embargo, las herramientas no siempre ofrecieron respuestas correctas. Algunas propuestas relacionadas con los datos, el código y la interpretación de los resultados contenían errores o imprecisiones, que se documentan en la sección siguiente. Por eso fue necesario verificar las sugerencias con el código, las fuentes originales y los resultados obtenidos.

En conclusión, la IA ayudó a agilizar el trabajo y a ampliar su alcance, pero la validación de los resultados y las decisiones finales siguieron siendo responsabilidad de los integrantes.

## 9. Cacería de la alucinación

Documentamos siete hallazgos en [`reporte/caceria_alucinacion.md`](caceria_alucinacion.md), cada uno con *prompt*, respuesta de la IA, sospecha, evidencia, corrección y lección. Cubren los tres módulos y cuatro categorías (Tabla 14).

| # | Módulo | Categoría | Error de la IA | Cómo se demostró |
|---|---|---|---|---|
| 1 | 3 | Código | Argumento obsoleto `labels` en el diagrama de caja | Firma de la versión instalada de Matplotlib |
| 2 | 3 | Datos del mundo real | Tratar el catálogo como 1.000 destinos distintos | Conteo: 5 nombres repetidos 200 veces |
| 3 | 3 | Matemáticas | Umbral de afinidad de 0,65 con muestreo de 4 negativos por positivo | La audiencia resultante era de 0 usuarios |
| 4 | 1 | Datos del mundo real | Festivos colombianos en fecha fija | Ley 51 de 1983 y pruebas unitarias |
| 5 | 2 | Conceptos | Partición aleatoria por imagen | 84 % de las imágenes evaluadas con un casi duplicado en entrenamiento |
| 6 | 1 | Código | Temporada alta planeada desde un origen de pronóstico inexistente | La tabla salía vacía («∞») |
| 7 | 1 | Conceptos | Cifra de resumen escrita antes de calcularla | Tabla de resultados del módulo |

*Tabla 14. Hallazgos de la cacería de la alucinación. Fuente: elaboración propia.*

La lección común es que los errores de la IA no se encuentran leyendo su respuesta, que siempre suena razonable, sino contrastándola con algo externo: los datos, la fuente primaria, una derivación o un experimento.

## 10. Referencias

Afridi, A. S., Kafy, A., Moon, M. N. N., & Shakil, M. S. (2024). *Multi-class driver behavior image dataset* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1

Afridi, A. S., Kafy, A., Moon, M. N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, Artículo 111529. https://doi.org/10.1016/j.dib.2025.111529

Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer normalization*. arXiv. https://arxiv.org/abs/1607.06450

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. En *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing* (pp. 1724–1734). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1179

Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954

Congreso de Colombia. (2021). *Ley 2101 de 2021, por medio de la cual se reduce la jornada laboral semanal de manera gradual*. https://funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848

Departamento Administrativo Nacional de Estadística. (2024). *Codificación de la División Político-Administrativa de Colombia (DIVIPOLA)* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/gdxc-w37w

He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. En *Proceedings of the 26th International Conference on World Wide Web* (pp. 173–182). https://doi.org/10.1145/3038912.3052569

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. En *2019 IEEE/CVF International Conference on Computer Vision* (pp. 1314–1324). IEEE. https://doi.org/10.1109/ICCV.2019.00140

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3.ª ed.). OTexts. https://otexts.com/fpp3/

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine Learning* (pp. 448–456). PMLR.

Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems, 20*(4), 422–446. https://doi.org/10.1145/582415.582418

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *3rd International Conference on Learning Representations*. https://arxiv.org/abs/1412.6980

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643

Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8), 30–37. https://doi.org/10.1109/MC.2009.263

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *7th International Conference on Learning Representations*. https://arxiv.org/abs/1711.05101

Mehra, A. (s. f.). *Travel recommendation dataset* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

Ministerio de Educación Nacional. (2007). *Decreto 1373 de 2007, por el cual se establece una semana de receso estudiantil*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=23889

Ministerio de Transporte. (2013). *Resolución 315 de 2013, por la cual se adoptan unas medidas para garantizar la seguridad en el transporte público terrestre automotor*. https://www.alcaldiabogota.gov.co/sisjur/normas/Norma1.jsp?i=51704

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. En *Advances in Neural Information Processing Systems 32* (pp. 8024–8035).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature, 323*, 533–536. https://doi.org/10.1038/323533a0

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *2017 IEEE International Conference on Computer Vision* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958.

Superintendencia de Transporte. (2021). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/eh75-8ah6

van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research, 9*, 2579–2605.
