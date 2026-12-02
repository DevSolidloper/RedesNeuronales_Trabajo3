# Módulo 1 — Preguntas de negocio

Red usada: **rnn**; modelo de referencia: **ets** (ambos elegidos por MASE de validación). Se dimensiona con **el cuantil 0,90**. Los parámetros operativos están en `configs/operacion.yaml` y son supuestos salvo donde se cita una norma.

## Parámetros por par de municipios

| par | sillas por despacho (ida) | sillas por despacho (vuelta) | horas por trayecto | vueltas por vehículo y día | conductores por vehículo en ruta |
|---|---|---|---|---|---|
| Bogotá ↔ Villavicencio | 24.5 | 28.5 | 3.5 | 2 | 1 |
| Armenia ↔ Pereira | 20.5 | 21.8 | 1.5 | 5 | 1 |
| Pasto ↔ Ipiales | 14.3 | 14.5 | 2.5 | 3 | 1 |
| Duitama ↔ Sogamoso | 19 | 19 | 1 | 8 | 1 |
| Bogotá ↔ Girardot | 30.4 | 39.2 | 3.5 | 2 | 1 |

## 1 y 2. Flota y conductores para los 30 días pronosticados desde 2026-03-01

Fórmulas (por par y día; s = ida, vuelta):

- despachos_s = ⌈ demanda_s / (capacidad_s × ocupación objetivo) ⌉
- vueltas = ⌊ horas de operación / (2 × (tiempo de viaje + tiempo en terminal)) ⌋
- vehículos = ⌈ máx(despachos_ida, despachos_vuelta) / vueltas ⌉
- conductores = ⌈ (despachos_ida + despachos_vuelta) × horas por trayecto / jornada diaria × (días de operación × jornada diaria / jornada semanal) / (1 − ausentismo) ⌉

| par | despachos_dia | vehiculos_medio | vehiculos_max | conductores_medio | conductores_max |
|---|---|---|---|---|---|
| Armenia ↔ Pereira | 203.4 | 26.8 | 39 | 51.6 | 74 |
| Bogotá ↔ Girardot | 111.6 | 35.4 | 116 | 65.9 | 172 |
| Bogotá ↔ Villavicencio | 201.1 | 65.3 | 109 | 118.4 | 184 |
| Duitama ↔ Sogamoso | 217.4 | 16 | 19 | 36.9 | 44 |
| Pasto ↔ Ipiales | 323.2 | 57.6 | 79 | 135.7 | 170 |

## Sensibilidad de la flota (vehículos-día en los 30 días; base = 6030)

Cada factor se mueve ±10 %. El parámetro operativo más influyente es **capacidad**.

| factor | cambio_menos_% | cambio_mas_% | amplitud_% |
|---|---|---|---|
| demanda | -10 | 9.8 | 19.8 |
| capacidad | 10.8 | -9 | 19.8 |
| ocupacion | 10.8 | -9 | 19.8 |
| horas_operacion | 18.6 | 0 | 18.6 |
| tiempo_viaje | 0 | 15.3 | 15.3 |

## 3. Valor del pronóstico en el periodo de prueba

Un «plan» es un pronóstico a 30 días desde un origen; se promedian todos los orígenes de la prueba. Un pasajero queda sin atender cuando la demanda real supera las sillas despachadas (capacidad completa, sin la holgura de la ocupación objetivo).

| modelo | dimensionado con | planes | pasajeros sin atender por plan | % de la demanda sin atender | vehículos-día sobrantes por plan | vehículos-día faltantes por plan | costo por plan (millones) |
|---|---|---|---|---|---|---|---|
| rnn | puntual | 155 | 5,714.53 | 1.16 | 734.23 | 299.37 | 465.13 |
| rnn | P90 | 155 | 759.84 | 0.15 | 1,615.36 | 67.17 | 668.94 |
| ets | puntual | 155 | 20,242.56 | 4.09 | 579.54 | 536.28 | 839.09 |
| ets | P90 | 155 | 3,573.33 | 0.72 | 1,497.37 | 125.75 | 706.15 |

Regla de decisión: conviene dimensionar con el P90 cuando un vehículo-día ocioso cuesta menos que esta cantidad de pasajeros perdidos:

| modelo | pasajeros evitados por vehículo-día extra |
|---|---|
| rnn | 5.6 |
| ets | 18.2 |

Con los costos supuestos (30,000 por pasajero sin atender y 400,000 por vehículo-día sobrante) la relación es de 13.3 pasajeros por vehículo-día.

## 4. Temporada alta (2023-12-15 a 2023-12-31) frente a una semana normal (2023-11-20 a 2023-11-26)

Planeado con el q90 de rnn desde el origen más reciente que cubre cada ventana completa (2023-11-19 para la semana normal y 2023-12-01 para la temporada alta).

| par | vehículos semana normal (máx.) | vehículos temporada alta (máx.) | vehículos adicionales | vehículos con la demanda real en alta (máx.) | conductores semana normal (máx.) | conductores temporada alta (máx.) | conductores adicionales | días de alta sobre el máximo normal |
|---|---|---|---|---|---|---|---|---|
| Bogotá ↔ Villavicencio | 81 | 173 | 92 | 100 | 136 | 279 | 143 | 16 |
| Armenia ↔ Pereira | 34 | 52 | 18 | 41 | 66 | 100 | 34 | 12 |
| Pasto ↔ Ipiales | 70 | 82 | 12 | 64 | 174 | 190 | 16 | 13 |
| Duitama ↔ Sogamoso | 19 | 23 | 4 | 22 | 45 | 53 | 8 | 10 |
| Bogotá ↔ Girardot | 37 | 227 | 190 | 172 | 67 | 311 | 244 | 17 |
