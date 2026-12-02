## 6. Discusión

### 6.1 ¿Qué aportó la red neuronal en cada módulo?

**Módulo 1.** Aportó precisión con consecuencias operativas. El MLP baja el MASE de prueba de 1,17 a 0,96 y la diferencia supera con holgura la variación entre semillas (desviación de 0,023). El costo de cómputo es bajo: 15 segundos por entrenamiento del MLP y dos minutos de la GRU, frente a 36 segundos de Holt-Winters. Se pierde interpretabilidad, porque Holt-Winters expone nivel, tendencia y estacionalidad y la red no. Para el negocio la diferencia es clara: 1,2 % de la demanda sin atender frente a 4,1 %. La elección entre MLP y GRU no es concluyente, pues cada una gana en un periodo.

**Módulo 2.** Aportó frente a la referencia, pero el nivel absoluto no alcanza para operar. La red convolucional supera a la regresión logística sobre características preentrenadas (0,65 frente a 0,48 de F1 macro en su mejor corrida) con 400 mil parámetros, y Grad-CAM muestra que se apoya en el conductor. Sin embargo, la variación entre semillas es grande, no hubo búsqueda de hiperparámetros y el ajuste fino, que en teoría debía ganar, quedó por debajo. Con 174 falsas alarmas por cada 1.000 imágenes el sistema no está listo para alertar en tiempo real.

**Módulo 3.** No aportó precisión. Ningún modelo supera al azar y la variación entre semillas es mayor que la diferencia entre modelos. Lo único que la red añade es cobertura del catálogo (19 % frente a 1 % de popularidad), a cambio de 28 mil parámetros y de menos transparencia. Con estos datos, la recomendación por popularidad es la opción razonable.

### 6.2 Aprendizajes

1. **La partición decide el resultado.** En imágenes, una partición aleatoria habría dejado casi duplicados en entrenamiento para el 84 % de las imágenes evaluadas. En series, un solo rasgo mal construido (el rezago anual con su bandera de disponibilidad) hundía el modelo fuera de tiempo sin que la prueba de 2023 lo mostrara.
2. **Una segunda prueba posterior vale la pena.** El desplome del MLP solo se vio en 2025–2026.
3. **Las semillas cambian las conclusiones.** En el Módulo 3, la corrida desplegada «gana» a popularidad y la media de 30 semillas «pierde». En el Módulo 2, {{M2_N}} semillas de la misma red van de {{M2_MIN}} a {{M2_MAX}} de F1.
4. **Los modelos de referencia bien ajustados son difíciles de superar** cuando los datos no tienen señal (Módulo 3) y fáciles cuando la tienen y la red recibe más información (calendario futuro en el Módulo 1).
5. **Leer la fuente primaria de los datos evita errores.** El diccionario de despachos no coincide con los datos, el artículo de las imágenes declara una resolución que los archivos no tienen y los datos de recomendación son sintéticos con un catálogo de 5 destinos.
6. **El aprendizaje por transferencia no es garantía.** Con imágenes pequeñas y pocos conductores, las características de ImageNet separaron las sesiones vistas y no generalizaron.
7. **La pérdida debe corresponder a la variable**, aunque la ganancia sea modesta: Poisson frente a error cuadrático mejoró el MASE en 0,03.
8. **El pronóstico solo vale por la decisión que cambia.** Traducirlo a pasajeros sin atender y vehículos sobrantes mostró que la elección entre puntual y P90 depende del modelo y de la relación de costos, no solo del error.
9. **Declarar lo que no se hizo es parte del resultado.** En el Módulo 2 faltaron la búsqueda de hiperparámetros y las semillas del ajuste fino, y las 30 semillas de la red convolucional quedaron incompletas.

