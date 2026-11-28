# Resumen de datos del Módulo 1 (demanda de pasajeros)

_Generado automáticamente por `describir.py`; no editar a mano._

## Conjunto de datos

- Fuente: datos.gov.co, id `eh75-8ah6`, «Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera» (Superintendencia de Transporte - SUPERTRANSPORTE, Bogotá D.C.). Licencia: Creative Commons Attribution | Share Alike 4.0 International.
- Fecha de descarga: 2026-11-28. Última actualización de la fuente: 2026-05-03.
- Registros del dataset completo: 49.202.812; variables: 10.
- Rango de fechas en el dataset: 2019-08-04 a 6202-04-13.
- Periodo analizado: 2021-01-01 a 2026-03-31 (1916 días). Tipos de despacho usados: ORIGEN.
- Registros con pasajeros = 0 y despachos > 0 (dataset completo): 6.576.784.

## Rutas seleccionadas

| Par | Ruta (origen → destino) | Pasajeros en el periodo |
|---|---|---|
| 11001<->50001 | 11001-50001 (BOGOTÁ, D.C. → VILLAVICENCIO) | 1.578.497 |
| 11001<->50001 | 50001-11001 (VILLAVICENCIO → BOGOTÁ, D.C.) | 3.683.739 |
| 63001<->66001 | 63001-66001 (ARMENIA → PEREIRA) | 1.722.065 |
| 63001<->66001 | 66001-63001 (PEREIRA → ARMENIA) | 3.274.604 |
| 52001<->52356 | 52001-52356 (PASTO → IPIALES) | 2.253.962 |
| 52001<->52356 | 52356-52001 (IPIALES → PASTO) | 2.235.960 |
| 15238<->15759 | 15238-15759 (DUITAMA → SOGAMOSO) | 2.483.792 |
| 15238<->15759 | 15759-15238 (SOGAMOSO → DUITAMA) | 1.850.452 |
| 11001<->25307 | 11001-25307 (BOGOTÁ, D.C. → GIRARDOT) | 1.474.014 |
| 11001<->25307 | 25307-11001 (GIRARDOT → BOGOTÁ, D.C.) | 2.425.042 |

## Series por ruta

| Ruta | Días | % días en meses incompletos | % días sin registro en meses completos | Pasajeros totales | Media diaria (días con registro) | Días ruta-día en cero | Días con prop. de despachos en cero alta | Días con ocupación imposible | Días atípicos |
|---|---|---|---|---|---|---|---|---|---|
| 11001-50001 (BOGOTÁ, D.C. → VILLAVICENCIO) | 1916 | 22.3 | 0.1 | 1.578.497 | 1 031.7 | 9 | 12 | 0 | 40 |
| 50001-11001 (VILLAVICENCIO → BOGOTÁ, D.C.) | 1916 | 22.3 | 0.5 | 3.683.739 | 2 410.8 | 7 | 74 | 0 | 17 |
| 63001-66001 (ARMENIA → PEREIRA) | 1916 | 22.3 | 0.3 | 1.722.065 | 1 135.9 | 1 | 1 | 0 | 4 |
| 66001-63001 (PEREIRA → ARMENIA) | 1916 | 22.3 | 0.3 | 3.274.604 | 2 161.5 | 0 | 2 | 0 | 2 |
| 52001-52356 (PASTO → IPIALES) | 1916 | 22.3 | 0.3 | 2.253.962 | 1 489.7 | 0 | 0 | 0 | 22 |
| 52356-52001 (IPIALES → PASTO) | 1916 | 22.3 | 0.3 | 2.235.960 | 1 457.6 | 0 | 0 | 0 | 6 |
| 15238-15759 (DUITAMA → SOGAMOSO) | 1916 | 22.3 | 0.7 | 2.483.792 | 1 638.4 | 19 | 36 | 0 | 4 |
| 15759-15238 (SOGAMOSO → DUITAMA) | 1916 | 22.3 | 0.3 | 1.850.452 | 1 214.2 | 11 | 14 | 0 | 21 |
| 11001-25307 (BOGOTÁ, D.C. → GIRARDOT) | 1916 | 22.3 | 0.1 | 1.474.014 | 962.2 | 14 | 16 | 0 | 71 |
| 25307-11001 (GIRARDOT → BOGOTÁ, D.C.) | 1916 | 22.3 | 0.1 | 2.425.042 | 1 588.1 | 12 | 13 | 0 | 49 |

Banderas (solo marcan, no eliminan): ruta-día en cero = día con despachos > 0 y pasajeros = 0 (toda la ruta-día);
proporción alta = despachos con cero pasajeros / despachos del día > 0.5; ocupación imposible =
pasajeros/despachos > 60; atípico = |x − mediana móvil| / (1,4826·MAD_ef) >
5, con MAD_ef = max(MAD, 0.05·mediana móvil, 1), ventana centrada de
28 días (mínimo 14 datos); los días de periodos incompletos no entran a la ventana.
Los días sin registro quedan con pasajeros = NaN.

## Cobertura mensual y periodos incompletos

Un mes es incompleto si sus filas son menos de 0.5 x la mediana mensual de filas
(987.072) desde 2021-01-01. Meses incompletos: 2021-05; 2024-01 a 2024-12; 2025-12; 2026-04
(15 de 64). La columna `periodo_incompleto` de la serie diaria marca sus días. Periodo analizado
(último mes completo): hasta 2026-03-31.

| Mes | Filas | % de la mediana | Pasajeros | Incompleto |
|---|---|---|---|---|
| 2021-01 | 801.799 | 81.2 | 4.595.204 |  |
| 2021-02 | 764.598 | 77.5 | 4.306.643 |  |
| 2021-03 | 897.459 | 90.9 | 5.478.071 |  |
| 2021-04 | 728.084 | 73.8 | 4.321.312 |  |
| 2021-05 | 407.620 | 41.3 | 2.166.088 | SÍ |
| 2021-06 | 746.693 | 75.6 | 4.590.585 |  |
| 2021-07 | 882.896 | 89.4 | 5.812.707 |  |
| 2021-08 | 915.965 | 92.8 | 6.374.594 |  |
| 2021-09 | 906.888 | 91.9 | 6.286.538 |  |
| 2021-10 | 956.698 | 96.9 | 7.249.212 |  |
| 2021-11 | 927.749 | 94.0 | 7.092.753 |  |
| 2021-12 | 1.023.317 | 103.7 | 9.292.568 |  |
| 2022-01 | 1.002.989 | 101.6 | 8.523.410 |  |
| 2022-02 | 874.044 | 88.5 | 6.643.276 |  |
| 2022-03 | 991.011 | 100.4 | 7.583.607 |  |
| 2022-04 | 987.809 | 100.1 | 8.409.434 |  |
| 2022-05 | 966.616 | 97.9 | 7.391.870 |  |
| 2022-06 | 986.334 | 99.9 | 8.015.174 |  |
| 2022-07 | 1.033.101 | 104.7 | 9.115.631 |  |
| 2022-08 | 1.029.568 | 104.3 | 8.693.394 |  |
| 2022-09 | 1.007.796 | 102.1 | 8.377.735 |  |
| 2022-10 | 1.036.180 | 105.0 | 9.031.525 |  |
| 2022-11 | 996.478 | 101.0 | 8.651.273 |  |
| 2022-12 | 1.106.919 | 112.1 | 10.905.662 |  |
| 2023-01 | 1.047.450 | 106.1 | 9.779.000 |  |
| 2023-02 | 916.540 | 92.9 | 7.355.168 |  |
| 2023-03 | 1.021.478 | 103.5 | 8.558.316 |  |
| 2023-04 | 1.012.420 | 102.6 | 9.182.223 |  |
| 2023-05 | 1.048.147 | 106.2 | 8.389.344 |  |
| 2023-06 | 1.033.601 | 104.7 | 9.338.433 |  |
| 2023-07 | 1.069.153 | 108.3 | 10.102.933 |  |
| 2023-08 | 1.059.645 | 107.4 | 9.262.535 |  |
| 2023-09 | 996.101 | 100.9 | 8.303.749 |  |
| 2023-10 | 1.048.934 | 106.3 | 9.111.514 |  |
| 2023-11 | 981.865 | 99.5 | 8.531.429 |  |
| 2023-12 | 1.071.531 | 108.6 | 10.567.338 |  |
| 2024-01 | 0 | 0.0 | 0 | SÍ |
| 2024-02 | 1.704 | 0.2 | 9.056 | SÍ |
| 2024-03 | 3.415 | 0.3 | 18.428 | SÍ |
| 2024-04 | 3.374 | 0.3 | 17.841 | SÍ |
| 2024-05 | 3.873 | 0.4 | 22.249 | SÍ |
| 2024-06 | 3.659 | 0.4 | 20.864 | SÍ |
| 2024-07 | 3.822 | 0.4 | 21.056 | SÍ |
| 2024-08 | 3.555 | 0.4 | 18.807 | SÍ |
| 2024-09 | 2.974 | 0.3 | 16.366 | SÍ |
| 2024-10 | 3.540 | 0.4 | 21.085 | SÍ |
| 2024-11 | 28.903 | 2.9 | 342.082 | SÍ |
| 2024-12 | 47.679 | 4.8 | 627.922 | SÍ |
| 2025-01 | 1.120.212 | 113.5 | 11.652.882 |  |
| 2025-02 | 974.073 | 98.7 | 8.744.633 |  |
| 2025-03 | 1.053.431 | 106.7 | 9.504.502 |  |
| 2025-04 | 1.058.730 | 107.3 | 10.273.977 |  |
| 2025-05 | 1.068.781 | 108.3 | 9.470.570 |  |
| 2025-06 | 1.076.262 | 109.0 | 10.600.950 |  |
| 2025-07 | 1.085.931 | 110.0 | 10.565.510 |  |
| 2025-08 | 1.082.115 | 109.6 | 10.588.398 |  |
| 2025-09 | 1.050.292 | 106.4 | 9.623.036 |  |
| 2025-10 | 1.070.305 | 108.4 | 10.378.365 |  |
| 2025-11 | 1.013.617 | 102.7 | 9.927.982 |  |
| 2025-12 | 13.286 | 1.3 | 87.722 | SÍ |
| 2026-01 | 1.082.851 | 109.7 | 11.590.575 |  |
| 2026-02 | 943.292 | 95.6 | 8.436.494 |  |
| 2026-03 | 1.006.152 | 101.9 | 9.206.188 |  |
| 2026-04 | 97.163 | 9.8 | 1.168.846 | SÍ |

Nota sobre 2021-05: hipótesis por verificar — coincide con el Paro Nacional de 2021 (bloqueos viales); podría ser caída
real de demanda y no de reporte. Pendiente verificar con fuente primaria.

## Partición temporal

| Partición | Inicio | Fin |
|---|---|---|
| entrenamiento | 2021-01-01 | 2022-12-31 |
| validacion | 2023-01-01 | 2023-06-30 |
| prueba | 2023-07-01 | 2023-12-31 |
| prueba_fuera_de_tiempo | 2025-01-01 | 2026-03-31 |
| pronostico_app | 2026-04-01 | 2026-04-30 |

Los días fuera de toda partición (2024, hueco de la fuente) quedan como `sin_uso`. Por ruta y partición (porcentaje y media diaria
calculados solo con días de meses completos; la media usa los días con dato):

| Ruta | Partición | Días | % sin registro (meses completos) | Media diaria de pasajeros |
|---|---|---|---|---|
| 11001-50001 | entrenamiento | 730 | 0.0 | 964.1 |
| 11001-50001 | validacion | 181 | 0.0 | 1 274.4 |
| 11001-50001 | prueba | 184 | 0.0 | 1 156.0 |
| 11001-50001 | prueba_fuera_de_tiempo | 455 | 0.2 | 1 070.1 |
| 11001-50001 | sin_uso | 366 | n/d | n/d |
| 50001-11001 | entrenamiento | 730 | 0.6 | 2 202.8 |
| 50001-11001 | validacion | 181 | 0.0 | 3 258.2 |
| 50001-11001 | prueba | 184 | 0.0 | 2 492.0 |
| 50001-11001 | prueba_fuera_de_tiempo | 455 | 0.7 | 2 547.3 |
| 50001-11001 | sin_uso | 366 | n/d | n/d |
| 63001-66001 | entrenamiento | 730 | 0.0 | 1 154.7 |
| 63001-66001 | validacion | 181 | 0.0 | 1 173.4 |
| 63001-66001 | prueba | 184 | 0.0 | 1 206.9 |
| 63001-66001 | prueba_fuera_de_tiempo | 455 | 0.9 | 1 091.3 |
| 63001-66001 | sin_uso | 366 | n/d | n/d |
| 66001-63001 | entrenamiento | 730 | 0.0 | 2 058.3 |
| 66001-63001 | validacion | 181 | 0.0 | 2 319.5 |
| 66001-63001 | prueba | 184 | 0.0 | 2 443.9 |
| 66001-63001 | prueba_fuera_de_tiempo | 455 | 1.2 | 2 236.0 |
| 66001-63001 | sin_uso | 366 | n/d | n/d |
| 52001-52356 | entrenamiento | 730 | 0.0 | 1 313.9 |
| 52001-52356 | validacion | 181 | 0.0 | 1 709.5 |
| 52001-52356 | prueba | 184 | 0.0 | 1 713.5 |
| 52001-52356 | prueba_fuera_de_tiempo | 455 | 1.2 | 1 678.5 |
| 52001-52356 | sin_uso | 366 | n/d | n/d |
| 52356-52001 | entrenamiento | 730 | 0.0 | 1 188.3 |
| 52356-52001 | validacion | 181 | 0.0 | 1 791.0 |
| 52356-52001 | prueba | 184 | 0.0 | 1 844.3 |
| 52356-52001 | prueba_fuera_de_tiempo | 455 | 1.2 | 1 694.5 |
| 52356-52001 | sin_uso | 366 | n/d | n/d |
| 15238-15759 | entrenamiento | 730 | 0.0 | 1 504.4 |
| 15238-15759 | validacion | 181 | 0.0 | 1 747.0 |
| 15238-15759 | prueba | 184 | 0.0 | 1 840.6 |
| 15238-15759 | prueba_fuera_de_tiempo | 455 | 2.6 | 1 838.7 |
| 15238-15759 | sin_uso | 366 | n/d | n/d |
| 15759-15238 | entrenamiento | 730 | 0.0 | 1 082.7 |
| 15759-15238 | validacion | 181 | 0.0 | 1 293.5 |
| 15759-15238 | prueba | 184 | 0.0 | 1 424.2 |
| 15759-15238 | prueba_fuera_de_tiempo | 455 | 0.9 | 1 387.9 |
| 15759-15238 | sin_uso | 366 | n/d | n/d |
| 11001-25307 | entrenamiento | 730 | 0.0 | 925.8 |
| 11001-25307 | validacion | 181 | 0.0 | 1 053.7 |
| 11001-25307 | prueba | 184 | 0.0 | 1 169.9 |
| 11001-25307 | prueba_fuera_de_tiempo | 455 | 0.2 | 969.0 |
| 11001-25307 | sin_uso | 366 | n/d | n/d |
| 25307-11001 | entrenamiento | 730 | 0.0 | 1 497.3 |
| 25307-11001 | validacion | 181 | 0.0 | 1 670.9 |
| 25307-11001 | prueba | 184 | 0.0 | 1 765.0 |
| 25307-11001 | prueba_fuera_de_tiempo | 455 | 0.5 | 1 736.1 |
| 25307-11001 | sin_uso | 366 | n/d | n/d |

## Proporción de despachos con cero pasajeros por ruta (días con despachos)

Se excluyen los días de `periodo_incompleto`.

| Ruta | Días con despachos | Mediana | P90 | Días prop. > umbral | Días ruta-día en cero |
|---|---|---|---|---|---|
| 11001-50001 | 1487 | 0.126 | 0.191 | 1 | 1 |
| 50001-11001 | 1481 | 0.036 | 0.340 | 58 | 4 |
| 63001-66001 | 1484 | 0.029 | 0.078 | 0 | 0 |
| 66001-63001 | 1483 | 0.015 | 0.030 | 2 | 0 |
| 52001-52356 | 1483 | 0.000 | 0.017 | 0 | 0 |
| 52356-52001 | 1483 | 0.007 | 0.027 | 0 | 0 |
| 15238-15759 | 1477 | 0.022 | 0.096 | 29 | 14 |
| 15759-15238 | 1484 | 0.094 | 0.182 | 4 | 3 |
| 11001-25307 | 1487 | 0.140 | 0.214 | 3 | 2 |
| 25307-11001 | 1486 | 0.031 | 0.067 | 4 | 3 |

## Ocupación pasajeros/despachos por ruta (días con despachos > 0)

Se excluyen los días de `periodo_incompleto`. Sirve para calibrar el umbral de ocupación imposible (60) frente a la capacidad de los vehículos.

| Ruta | Días | P50 | P99 | Máximo |
|---|---|---|---|---|
| 11001-50001 | 1487 | 9.1 | 22.0 | 24.5 |
| 50001-11001 | 1481 | 13.1 | 24.0 | 28.3 |
| 63001-66001 | 1484 | 10.9 | 14.5 | 16.5 |
| 66001-63001 | 1483 | 12.1 | 15.3 | 16.9 |
| 52001-52356 | 1483 | 11.3 | 13.9 | 15.5 |
| 52356-52001 | 1483 | 11.3 | 14.3 | 16.6 |
| 15238-15759 | 1477 | 8.3 | 13.4 | 19.0 |
| 15759-15238 | 1484 | 6.3 | 9.8 | 16.0 |
| 11001-25307 | 1487 | 4.6 | 14.5 | 25.4 |
| 25307-11001 | 1486 | 8.3 | 22.3 | 25.1 |

## Inconsistencias diccionario vs. datos

- **clase_vehiculo**. Diccionario: «Identificador numérico dado por el RUNT». Datos: 6 valores distintos (AUTOMOVIL, BUS, BUSETA, CAMIONETA, CAMPERO, MICROBUS); 0 son numéricos. Inconsistente: los valores son texto, no un identificador numérico.
- **tipo_despacho**. Diccionario: «1 = Si el despacho de la ruta es en origen, y 2 = Si el despacho de la ruta es en transito». Datos: ORIGEN, TRANSITO (texto, no 1/2). Inconsistente.
- **municipio_destino_ruta**. Diccionario: «Código Divipola del departamento de destino de la ruta», pero el campo se llama municipio. Longitud de los códigos de destino: 5 dígitos: 49.202.812 filas; de origen: 5 dígitos: 49.202.812 filas. Cruce con DIVIPOLA (rutas del periodo, ponderado por pasajeros): 99.95% de los pasajeros tiene destino que es código de municipio y 0.00% solo coincide con código de departamento; el origen es municipio en 100.00%. Rutas de destino sin cruce con DIVIPOLA: 6 de 1980. Rutas seleccionadas con nombre de destino: 9 de 9.
- **nivel_servicio**. Diccionario: «1 BASICO - CORRIENTE 2 LUJO 3 CORRIENTE DIRECTO» (categorías esperadas: BASICO, BASICO - CORRIENTE, CORRIENTE, CORRIENTE DIRECTO, LUJO). Observados: BASICO, LUJO, PREFERENCIAL DE LUJO. Valores no previstos en el diccionario: PREFERENCIAL DE LUJO.
- **cobertura temporal**. La descripción del dataset no advierte que haya periodos con reporte incompleto, pero la cobertura mensual muestra 15 meses con menos de 50% de la mediana mensual de filas (987.072): 2021-05; 2024-01 a 2024-12; 2025-12; 2026-04. Detalle: 2021-05: 407.620 filas (41.3% de la mediana); 2024-01: 0 filas (0.0% de la mediana); 2024-02: 1.704 filas (0.2% de la mediana); 2024-03: 3.415 filas (0.3% de la mediana); 2024-04: 3.374 filas (0.3% de la mediana); 2024-05: 3.873 filas (0.4% de la mediana); 2024-06: 3.659 filas (0.4% de la mediana); 2024-07: 3.822 filas (0.4% de la mediana); 2024-08: 3.555 filas (0.4% de la mediana); 2024-09: 2.974 filas (0.3% de la mediana); 2024-10: 3.540 filas (0.4% de la mediana); 2024-11: 28.903 filas (2.9% de la mediana); 2024-12: 47.679 filas (4.8% de la mediana); 2025-12: 13.286 filas (1.3% de la mediana); 2026-04: 97.163 filas (9.8% de la mediana).
- **fecha_despacho**. Descripción del dataset: «disponibles desde 1 de enero de 2021». Datos: mínima 2019-08-04, máxima 6202-04-13. Filas con fecha anterior a 2021-01-01: 14.342; posterior a 2026-03-31: 97.166; posterior a la fecha de consulta (2026-11-28): 3.

## Figuras

- `modulo1_demanda/figures/m1_series_rutas.png`
- `modulo1_demanda/figures/m1_dias_anomalos.png`
- `modulo1_demanda/figures/m1_cobertura_mensual.png`
