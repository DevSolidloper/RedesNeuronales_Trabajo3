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

