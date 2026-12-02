# Comparación de modelos — Módulo 1 (pronóstico de demanda a 30 días)

Generado por `src/reporte.py` desde los archivos de `resultados/` y `models/` (todas las cifras salen de ellos). Particiones: entrenamiento 2021-2022, validación ene-jun 2023 (elige hiperparámetros), prueba jul-dic 2023 y prueba fuera de tiempo 2025-01 a 2026-03 (sin reentrenar). Orígenes diarios (`paso_origen`); los 30 objetivos de cada origen caen dentro de la partición, por lo que las muestras de un mismo origen y de orígenes vecinos están muy solapadas: las diferencias pequeñas entre modelos no son concluyentes. Los días con anomalías enmascaradas y los de periodos incompletos no entran a ninguna métrica.

## Resumen

- Prueba (jul-dic 2023): menor MASE medio = MLP (0.957); orden: MLP 0.957 < RNN 1.064 < ETS (Holt-Winters) 1.169 < Ridge (lineal) 1.186 < Ingenuo estacional 1.338 (redes: media de las semillas).
- Prueba fuera de tiempo (2025-01 a 2026-03): menor MASE medio = RNN (1.029); orden: RNN 1.029 < MLP 1.106 < ETS (Holt-Winters) 1.306 < Ingenuo estacional 1.529 < Ridge (lineal) 1.650 (redes: media de las semillas).
- Referencia: el ingenuo estacional tiene MASE 1.338 en prueba y 1.529 fuera de tiempo.
- MLP: MASE de prueba por semilla entre 0.914 y 1.009 (desv. est. 0.023, 30 semillas); fuera de tiempo entre 1.073 y 1.144.
- RNN: MASE de prueba por semilla entre 0.980 y 1.198 (desv. est. 0.048, 30 semillas); fuera de tiempo entre 0.982 y 1.121.

## Prueba (jul-dic 2023)

| Modelo | MAE | RMSE | MASE | Sesgo (ŷ−y) | Cobertura P90 | Pinball 0.9 | MASE mejor / peor semilla | Parámetros entrenables | Configuraciones probadas | Búsqueda (s, pared) | Entrenamiento o predicción (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ingenuo estacional (determinista, una corrida) | 367.0 | 654.6 | 1.338 | 15.3 | 0.886 | 89.2 | — | 0 | — | — | 0.0 |
| Ridge (lineal) (determinista, una corrida) | 306.6 | 457.9 | 1.186 | 103.2 | 0.952 | 75.6 | — | 28170 | 7 | 30 | 1.7 |
| ETS (Holt-Winters) (determinista, una corrida) | 325.9 | 550.4 | 1.169 | 13.3 | 0.880 | 76.1 | — | 0 | 18 | 876 | 36.4 |
| MLP (media ± desv. est., 30 semillas) | 254.5 ± 5.4 | 408.8 ± 6.9 | 0.957 ± 0.023 | 16.7 ± 29.0 | 0.838 ± 0.031 | 63.5 ± 3.0 | 0.914 / 1.009 | 198540 | 30 | 314 | 15.0 por semilla |
| RNN (media ± desv. est., 30 semillas) | 286.9 ± 11.3 | 502.1 ± 20.0 | 1.064 ± 0.048 | 135.5 ± 26.1 | 0.913 ± 0.015 | 62.4 ± 2.1 | 0.980 / 1.198 | 34858 | 30 | 409 | 119.9 por semilla |

MAE, RMSE, sesgo y pinball en pasajeros por día (agregados entre rutas); MASE = media entre rutas; cobertura = fracción de objetivos con y ≤ q90 (nominal 0.90). El cuantil del ingenuo, Ridge y ETS es empírico, calibrado en validación. El tiempo de predicción de ETS incluye todos sus ajustes (uno por ruta y origen).

### MASE por ruta — Prueba (jul-dic 2023)

| Modelo | 11001-50001 | 50001-11001 | 63001-66001 | 66001-63001 | 52001-52356 | 52356-52001 | 15238-15759 | 15759-15238 | 11001-25307 | 25307-11001 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ingenuo estacional | 1.488 | 1.861 | 1.193 | 1.227 | 1.207 | 1.174 | 1.410 | 1.202 | 1.212 | 1.408 |
| Ridge (lineal) | 1.101 | 1.431 | 1.452 | 0.910 | 1.101 | 1.528 | 1.203 | 1.125 | 0.894 | 1.117 |
| ETS (Holt-Winters) | 1.414 | 1.621 | 1.018 | 1.108 | 1.010 | 0.893 | 1.065 | 0.943 | 1.305 | 1.310 |
| MLP (media de semillas) | 0.912 | 1.406 | 0.865 | 0.782 | 0.991 | 1.171 | 1.098 | 1.015 | 0.550 | 0.782 |
| RNN (media de semillas) | 1.352 | 1.657 | 0.824 | 0.652 | 1.216 | 1.424 | 1.080 | 0.955 | 0.707 | 0.777 |

### MAE por bloque de horizonte — Prueba (jul-dic 2023)

| Modelo | h = 1-7 | h = 8-14 | h = 15-30 |
|---|---|---|---|
| Ingenuo estacional | 321.5 | 372.8 | 384.5 |
| Ridge (lineal) | 288.2 | 302.4 | 316.5 |
| ETS (Holt-Winters) | 281.2 | 332.0 | 342.8 |
| MLP (media de semillas) | 239.8 | 254.4 | 260.9 |
| RNN (media de semillas) | 262.8 | 273.7 | 303.2 |

## Prueba fuera de tiempo (2025-01 a 2026-03)

| Modelo | MAE | RMSE | MASE | Sesgo (ŷ−y) | Cobertura P90 | Pinball 0.9 | MASE mejor / peor semilla | Parámetros entrenables | Configuraciones probadas | Búsqueda (s, pared) | Entrenamiento o predicción (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ingenuo estacional (determinista, una corrida) | 399.1 | 705.9 | 1.529 | -3.0 | 0.863 | 112.0 | — | 0 | — | — | 0.0 |
| Ridge (lineal) (determinista, una corrida) | 386.4 | 584.3 | 1.650 | -240.2 | 0.700 | 113.9 | — | 28170 | 7 | 30 | 1.7 |
| ETS (Holt-Winters) (determinista, una corrida) | 347.7 | 611.1 | 1.306 | 0.9 | 0.858 | 95.0 | — | 0 | 18 | 876 | 36.4 |
| MLP (media ± desv. est., 30 semillas) | 279.0 ± 4.4 | 457.2 ± 6.9 | 1.106 ± 0.017 | -12.3 ± 14.8 | 0.817 ± 0.019 | 72.2 ± 1.9 | 1.073 / 1.144 | 198540 | 30 | 314 | 15.0 por semilla |
| RNN (media ± desv. est., 30 semillas) | 261.2 ± 5.3 | 439.9 ± 7.7 | 1.029 ± 0.029 | 0.5 ± 16.5 | 0.849 ± 0.017 | 63.8 ± 1.7 | 0.982 / 1.121 | 34858 | 30 | 409 | 119.9 por semilla |

MAE, RMSE, sesgo y pinball en pasajeros por día (agregados entre rutas); MASE = media entre rutas; cobertura = fracción de objetivos con y ≤ q90 (nominal 0.90). El cuantil del ingenuo, Ridge y ETS es empírico, calibrado en validación. El tiempo de predicción de ETS incluye todos sus ajustes (uno por ruta y origen).

### MASE por ruta — Prueba fuera de tiempo (2025-01 a 2026-03)

| Modelo | 11001-50001 | 50001-11001 | 63001-66001 | 66001-63001 | 52001-52356 | 52356-52001 | 15238-15759 | 15759-15238 | 11001-25307 | 25307-11001 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ingenuo estacional | 1.391 | 1.716 | 1.337 | 1.388 | 1.606 | 1.694 | 1.991 | 1.448 | 1.263 | 1.459 |
| Ridge (lineal) | 0.927 | 1.454 | 0.911 | 1.459 | 2.603 | 2.744 | 2.082 | 2.496 | 0.830 | 0.994 |
| ETS (Holt-Winters) | 1.289 | 1.422 | 1.159 | 1.240 | 1.251 | 1.264 | 1.530 | 1.102 | 1.377 | 1.428 |
| MLP (media de semillas) | 0.832 | 1.275 | 0.907 | 0.962 | 1.391 | 1.401 | 1.522 | 1.325 | 0.589 | 0.858 |
| RNN (media de semillas) | 0.795 | 1.326 | 0.790 | 0.756 | 1.264 | 1.410 | 1.444 | 1.359 | 0.480 | 0.671 |

### MAE por bloque de horizonte — Prueba fuera de tiempo (2025-01 a 2026-03)

| Modelo | h = 1-7 | h = 8-14 | h = 15-30 |
|---|---|---|---|
| Ingenuo estacional | 372.7 | 395.5 | 413.1 |
| Ridge (lineal) | 362.8 | 391.8 | 395.1 |
| ETS (Holt-Winters) | 305.1 | 345.3 | 368.8 |
| MLP (media de semillas) | 264.1 | 275.1 | 287.7 |
| RNN (media de semillas) | 249.9 | 256.7 | 268.6 |

## Modelos base (config por defecto, una semilla)

| Modelo | Partición | MAE | RMSE | MASE | sesgo | cobertura_p90 | pinball |
|---|---|---|---|---|---|---|---|
| Ingenuo estacional | prueba | 367.0 | 654.6 | 1.338 | 15.3 | 0.886 | 89.2 |
| Ingenuo estacional | prueba_fuera_de_tiempo | 399.1 | 705.9 | 1.529 | -3.0 | 0.863 | 112.0 |
| Ridge (lineal) | prueba | 306.6 | 457.9 | 1.186 | 103.2 | 0.952 | 75.6 |
| Ridge (lineal) | prueba_fuera_de_tiempo | 386.4 | 584.3 | 1.650 | -240.2 | 0.700 | 113.9 |
| ETS (Holt-Winters) | prueba | 329.0 | 566.7 | 1.179 | 14.7 | 0.891 | 76.1 |
| ETS (Holt-Winters) | prueba_fuera_de_tiempo | 348.9 | 610.6 | 1.312 | 0.3 | 0.868 | 94.6 |
| MLP | prueba | 258.6 | 414.0 | 0.999 | 24.2 | 0.882 | 59.7 |
| MLP | prueba_fuera_de_tiempo | 439.6 | 619.2 | 1.931 | -339.8 | 0.449 | 182.5 |
| RNN | prueba | 342.0 | 611.9 | 1.248 | 262.7 | 0.956 | 68.9 |
| RNN | prueba_fuera_de_tiempo | 286.2 | 469.5 | 1.153 | -83.1 | 0.752 | 80.7 |

## Experimento: rezago anual y colapso fuera de tiempo del MLP

Hipótesis: en 2025 el rezago anual (t+h−364) nunca está disponible (falta 2024 en la fuente) y en entrenamiento solo faltaba en 2021 (demanda baja), así que la bandera de disponibilidad puede actuar como "estamos en 2021". MLP con la config base, 5 semillas por variante.

| Variante | Prueba MASE | Prueba sesgo | Prueba cobertura | Fuera de tiempo MASE | Fuera de tiempo sesgo | Fuera de tiempo cobertura |
|---|---|---|---|---|---|---|
| rezago_si | 1.029 ± 0.050 | 1.5 ± 48.0 | 0.844 ± 0.041 | 1.703 ± 0.186 | -258.9 ± 65.7 | 0.554 ± 0.093 |
| rezago_no | 0.968 ± 0.029 | -22.6 ± 24.5 | 0.847 ± 0.026 | 1.099 ± 0.036 | 13.7 ± 23.7 | 0.850 ± 0.025 |
| rezago_si_ocultar_0.5 | 0.982 ± 0.021 | 40.4 ± 41.4 | 0.885 ± 0.028 | 1.123 ± 0.027 | 4.8 ± 14.4 | 0.853 ± 0.023 |

Criterio: la hipótesis se considera respaldada si una variante baja el MASE fuera de tiempo medio en más de una desviación estándar de la variante con rezago (0.186). Resultado: rezago_no: MASE fuera de tiempo 1.099 frente a 1.703 con rezago (diferencia +0.604); rezago_si_ocultar_0.5: MASE fuera de tiempo 1.123 frente a 1.703 con rezago (diferencia +0.580). **Respaldada** por rezago_no, rezago_si_ocultar_0.5.

## Ablación de la pérdida (MLP con su mejor config)

| Pérdida puntual | Semillas | Prueba MAE | Prueba RMSE | Prueba MASE | Prueba sesgo | Prueba cobertura_p90 | Prueba pinball |
|---|---|---|---|---|---|---|---|
| poisson | 10 | 253.0 ± 4.6 | 407.8 ± 5.8 | 0.950 ± 0.019 | 16.2 ± 16.6 | 0.838 ± 0.020 | 62.8 ± 2.6 |
| mse | 10 | 261.0 ± 4.4 | 417.4 ± 5.0 | 0.979 ± 0.020 | 23.5 ± 33.1 | 0.845 ± 0.031 | 64.9 ± 3.0 |

Diferencia de MASE de prueba (mse − poisson) = +0.028 (desv. est. por semilla: poisson 0.019, mse 0.020).

## Presupuesto de la búsqueda

| Familia | Configuraciones | Tiempo de pared (s) | Tiempo de CPU sumado (s) | Mejor MASE de validación |
|---|---|---|---|---|
| MLP | 30 | 313.9 | 1924.0 | 1.0434 |
| Ridge (lineal) | 7 | 29.8 | 86.0 | 1.2297 |
| RNN | 30 | 408.9 | 2005.7 | 0.9218 |
| ETS (Holt-Winters) | 18 | 875.8 | 5093.1 | 1.2268 |

## Días enmascarados por anomalía (objetivos no válidos)

Banderas: flag_prop_cero_alta, flag_cero_pasajeros. Días con despachos normales y más de 50 % de ellos con cero pasajeros se interpretan como falla de reporte (p. ej. Villavicencio → Bogotá, 14-28 de marzo de 2022), no como demanda.

| Ruta | entrenamiento | prueba | prueba_fuera_de_tiempo | validacion |
|---|---|---|---|---|
| 11001-25307 | 0 | 0 | 3 | 0 |
| 11001-50001 | 0 | 0 | 1 | 0 |
| 15238-15759 | 5 | 4 | 17 | 3 |
| 15759-15238 | 0 | 0 | 1 | 3 |
| 25307-11001 | 1 | 0 | 1 | 2 |
| 50001-11001 | 53 | 0 | 3 | 2 |
| 52001-52356 | 0 | 0 | 0 | 0 |
| 52356-52001 | 0 | 0 | 0 | 0 |
| 63001-66001 | 0 | 0 | 0 | 0 |
| 66001-63001 | 0 | 0 | 0 | 2 |
