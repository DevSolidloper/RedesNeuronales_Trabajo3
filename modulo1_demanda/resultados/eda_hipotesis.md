# Análisis descriptivo con hipótesis — Módulo 1

Datos usados: particiones entrenamiento, validacion, prueba (2021-01-01 a 2023-12-31). **No se usaron 2025-2026** ni 2024 para formular ni confirmar hipótesis. Se excluyen los días con `periodo_incompleto` o `dia_sin_registro`. Variable: pasajeros por ruta y día (tipo de despacho de la config de datos).

## Método

- Intervalos bootstrap percentil al 95 % con 2000 remuestreos y semilla 20260 (todos los parámetros están en la sección `eda` de `configs/datos.yaml`).
- H1: remuestreo de semanas completas (lunes a domingo). H4, H5, H6 y H7: bootstrap por bloques circulares de 7 días (respeta la autocorrelación semanal). H2 y H3: remuestreo de eventos o de razones por día (pocos eventos: los IC son orientativos).
- Una hipótesis se declara **confirmada en una ruta** si el IC cumple el criterio indicado; a nivel de hipótesis es **confirmada** si lo está en todas las rutas, **no confirmada** si en ninguna y **mixta** en otro caso.
- Se prueban muchas hipótesis y rutas sin corrección por comparaciones múltiples; los veredictos son descriptivos.

## Hipótesis (formuladas antes de ver los resultados)

| Id | Enunciado | Medida de efecto por ruta | Criterio de confirmación en una ruta |
|---|---|---|---|
| H1a | La demanda difiere sistemáticamente entre días de la semana. | Perfil = demanda del día / media de su semana; amplitud (máx − mín). | El IC del perfil de al menos un día excluye 1. |
| H1b | Viernes y domingo son los días más altos. | Promedio de (perfil viernes, perfil domingo) − 1. | Los IC del perfil de viernes y de domingo están por encima de 1. |
| H2a | Los lunes festivos (regreso de puente) tienen más demanda que lunes normales del mismo mes ±1. | Media de demanda del evento / media de controles (mismo día de la semana, ±30 días) − 1. | IC > 0. |
| H2b | Los viernes víspera de puente tienen más demanda que viernes normales. | Igual que H2a. | IC > 0. |
| H3 | La Semana Santa difiere de las semanas alrededor (2 antes y 2 después), con efecto por día (Jueves y Viernes Santo vs domingo de Resurrección). | Razón de cada día frente a la media del mismo día de la semana en las semanas de control − 1. | IC no contiene 0 (cualquier signo). |
| H4 | Del 15 de diciembre al 15 de enero la demanda difiere de la de noviembre. | Promedio por año de (media de temporada / media de noviembre) − 1. | IC no contiene 0. |
| H5 | En vacaciones escolares de mitad de año la demanda difiere de la de mayo. | Igual que H4 con el rango de vacaciones (supuesto de la config) y mayo. | IC no contiene 0. |
| H6 | La demanda crece de 2021 a 2023 (recuperación pospandemia). | Cambio relativo de la media anual 2023 vs 2021 (meses comunes) y pendiente de la media móvil de 365 días. | IC del cambio > 0 y pendiente > 0. |
| H7 | Existe asimetría entre los dos sentidos de un mismo par. | log(media de pasajeros del sentido A / sentido B) en días con dato en ambos; A = sentido que sale del municipio de menor código DIVIPOLA. | IC del log-cociente no contiene 0 (el signo dice qué sentido es mayor). |

## Resumen por hipótesis

| Hipótesis | Efecto | Rutas | Confirmada en | De ellas, positivo | De ellas, negativo | Mediana | Rango | Veredicto |
|---|---|---|---|---|---|---|---|---|
| H1 | H1a: difiere entre días (amplitud del perfil) | 10 | 10 | 10 | 0 | +32.3 % | +20.6 % a +74.2 % | confirmada |
| H1 | H1b: viernes y domingo más altos | 10 | 2 | 2 | 0 | +4.7 % | -9.0 % a +13.4 % | mixta |
| H2 | H2a: lunes festivo | 10 | 5 | 5 | 0 | +2.8 % | -33.5 % a +118.4 % | mixta |
| H2 | H2b: viernes víspera de puente | 10 | 7 | 7 | 0 | +8.1 % | +0.3 % a +59.6 % | mixta |
| H3 | Semana Santa completa | 10 | 7 | 6 | 1 | +20.4 % | -17.0 % a +152.0 % | mixta |
| H3 | Jueves y Viernes Santo | 10 | 3 | 1 | 2 | -1.7 % | -74.0 % a +211.3 % | mixta |
| H3 | Domingo de Resurrección | 10 | 9 | 9 | 0 | +45.5 % | +10.1 % a +187.7 % | mixta |
| H4 | Temporada 15-dic a 15-ene vs noviembre | 10 | 7 | 7 | 0 | +17.4 % | +0.4 % a +98.6 % | mixta |
| H5 | Vacaciones de mitad de año vs mayo | 10 | 7 | 7 | 0 | +14.0 % | +3.0 % a +114.5 % | mixta |
| H6 | Media anual 2023 vs 2021 (y pendiente MA365 > 0) | 10 | 10 | 10 | 0 | +49.2 % | +14.8 % a +112.2 % | confirmada |
| H6 | Media anual 2022 vs 2021 | 10 | 10 | 10 | 0 | +48.6 % | +20.8 % a +99.6 % | confirmada |
| H7 | log(sentido A / sentido B) | 5 | 5 | 2 | 3 | -0.46 | -0.84 a +0.31 | confirmada |

## Resultados por ruta (efecto [IC 95 %])

### H1. Día de la semana

| Ruta | H1a: difiere entre días (amplitud del perfil) | H1b: viernes y domingo más altos |
|---|---|---|
| Bogotá → Girardot | +74.2 % [+63.6 %; +87.3 %] — confirmada (n=150) | +13.4 % [+11.1 %; +15.7 %] — no confirmada (n=150) |
| Girardot → Bogotá | +47.7 % [+43.1 %; +54.7 %] — confirmada (n=150) | +10.3 % [+7.4 %; +13.1 %] — no confirmada (n=150) |
| Bogotá → Villavicencio | +28.4 % [+23.5 %; +33.6 %] — confirmada (n=150) | +3.7 % [+1.7 %; +5.5 %] — no confirmada (n=150) |
| Villavicencio → Bogotá | +20.6 % [+15.9 %; +28.3 %] — confirmada (n=148) | +5.4 % [+2.1 %; +9.0 %] — no confirmada (n=148) |
| Duitama → Sogamoso | +35.9 % [+32.4 %; +41.7 %] — confirmada (n=150) | -9.0 % [-11.0 %; -7.1 %] — no confirmada (n=150) |
| Sogamoso → Duitama | +23.7 % [+20.7 %; +27.4 %] — confirmada (n=150) | -5.8 % [-7.1 %; -4.6 %] — no confirmada (n=150) |
| Pasto → Ipiales | +32.9 % [+30.0 %; +36.5 %] — confirmada (n=150) | +3.9 % [+2.6 %; +5.1 %] — no confirmada (n=150) |
| Ipiales → Pasto | +27.6 % [+24.9 %; +31.6 %] — confirmada (n=150) | -1.9 % [-3.1 %; -0.6 %] — no confirmada (n=150) |
| Armenia → Pereira | +31.6 % [+29.2 %; +34.3 %] — confirmada (n=150) | +8.7 % [+7.6 %; +9.9 %] — confirmada (n=150) |
| Pereira → Armenia | +34.9 % [+32.3 %; +37.4 %] — confirmada (n=150) | +6.1 % [+5.1 %; +7.1 %] — confirmada (n=150) |

### H2. Festivos y puentes

| Ruta | H2a: lunes festivo | H2b: viernes víspera de puente |
|---|---|---|
| Bogotá → Girardot | -4.5 % [-10.1 %; +1.4 %] — no confirmada (n=28) | +59.6 % [+44.5 %; +76.6 %] — confirmada (n=28) |
| Girardot → Bogotá | +118.4 % [+91.9 %; +144.0 %] — confirmada (n=28) | +4.8 % [-1.2 %; +11.3 %] — no confirmada (n=28) |
| Bogotá → Villavicencio | +10.0 % [+2.9 %; +17.6 %] — confirmada (n=28) | +54.3 % [+41.8 %; +67.0 %] — confirmada (n=28) |
| Villavicencio → Bogotá | +53.3 % [+34.8 %; +72.2 %] — confirmada (n=27) | +19.9 % [+7.9 %; +32.2 %] — confirmada (n=27) |
| Duitama → Sogamoso | -33.5 % [-42.7 %; -25.4 %] — no confirmada (n=28) | +11.7 % [+5.5 %; +17.9 %] — confirmada (n=28) |
| Sogamoso → Duitama | -20.2 % [-27.6 %; -13.6 %] — no confirmada (n=28) | +1.9 % [-1.7 %; +5.3 %] — no confirmada (n=28) |
| Pasto → Ipiales | -16.9 % [-20.4 %; -13.5 %] — no confirmada (n=28) | +4.6 % [+1.6 %; +7.5 %] — confirmada (n=28) |
| Ipiales → Pasto | -7.5 % [-10.7 %; -4.3 %] — no confirmada (n=28) | +0.3 % [-4.8 %; +4.8 %] — no confirmada (n=28) |
| Armenia → Pereira | +26.7 % [+18.3 %; +35.1 %] — confirmada (n=28) | +7.3 % [+4.0 %; +10.9 %] — confirmada (n=28) |
| Pereira → Armenia | +11.2 % [+4.7 %; +17.3 %] — confirmada (n=28) | +8.9 % [+5.8 %; +12.2 %] — confirmada (n=28) |

### H3. Semana Santa

| Ruta | Semana Santa completa | Jueves y Viernes Santo | Domingo de Resurrección |
|---|---|---|---|
| Bogotá → Girardot | +152.0 % [+81.2 %; +229.2 %] — confirmada (n=24) | +211.3 % [+49.9 %; +389.4 %] — confirmada (n=6) | +22.8 % [+12.5 %; +37.5 %] — confirmada (n=3) |
| Girardot → Bogotá | +49.1 % [+18.2 %; +82.5 %] — confirmada (n=24) | -1.3 % [-13.6 %; +10.9 %] — no confirmada (n=6) | +187.7 % [+116.5 %; +306.9 %] — confirmada (n=3) |
| Bogotá → Villavicencio | +79.6 % [+45.2 %; +114.3 %] — confirmada (n=24) | +33.5 % [-25.5 %; +94.9 %] — no confirmada (n=6) | +115.0 % [+62.4 %; +190.0 %] — confirmada (n=3) |
| Villavicencio → Bogotá | +49.1 % [+20.9 %; +77.3 %] — confirmada (n=24) | -18.7 % [-47.1 %; +12.2 %] — no confirmada (n=6) | +166.4 % [+88.7 %; +272.6 %] — confirmada (n=3) |
| Duitama → Sogamoso | -17.0 % [-32.1 %; -3.3 %] — confirmada (n=24) | -74.0 % [-89.7 %; -56.8 %] — confirmada (n=6) | +24.8 % [+13.0 %; +36.5 %] — confirmada (n=3) |
| Sogamoso → Duitama | -8.5 % [-26.1 %; +9.0 %] — no confirmada (n=24) | -67.7 % [-87.3 %; -47.3 %] — confirmada (n=6) | +39.3 % [+26.7 %; +53.0 %] — confirmada (n=3) |
| Pasto → Ipiales | +9.6 % [-4.6 %; +23.6 %] — no confirmada (n=24) | -2.2 % [-38.9 %; +40.3 %] — no confirmada (n=6) | +10.1 % [-0.5 %; +23.6 %] — no confirmada (n=3) |
| Ipiales → Pasto | +4.8 % [-6.1 %; +15.0 %] — no confirmada (n=24) | -8.7 % [-38.7 %; +24.6 %] — no confirmada (n=6) | +30.8 % [+25.2 %; +37.0 %] — confirmada (n=3) |
| Armenia → Pereira | +22.7 % [+11.7 %; +35.3 %] — confirmada (n=24) | +13.9 % [-2.0 %; +29.3 %] — no confirmada (n=6) | +83.3 % [+66.9 %; +102.2 %] — confirmada (n=3) |
| Pereira → Armenia | +18.0 % [+8.0 %; +28.3 %] — confirmada (n=24) | +14.3 % [-9.2 %; +38.9 %] — no confirmada (n=6) | +51.6 % [+41.4 %; +68.5 %] — confirmada (n=3) |

### H4. Fin de año

| Ruta | Temporada 15-dic a 15-ene vs noviembre |
|---|---|
| Bogotá → Girardot | +98.6 % [+50.0 %; +157.3 %] — confirmada (n=3) |
| Girardot → Bogotá | +30.0 % [+14.3 %; +48.6 %] — confirmada (n=3) |
| Bogotá → Villavicencio | +58.6 % [+42.9 %; +76.0 %] — confirmada (n=3) |
| Villavicencio → Bogotá | +23.6 % [+2.2 %; +43.4 %] — confirmada (n=3) |
| Duitama → Sogamoso | +0.4 % [-5.4 %; +7.0 %] — no confirmada (n=3) |
| Sogamoso → Duitama | +4.1 % [-0.1 %; +8.8 %] — no confirmada (n=3) |
| Pasto → Ipiales | +6.8 % [+2.7 %; +11.1 %] — confirmada (n=3) |
| Ipiales → Pasto | +3.1 % [-2.4 %; +8.8 %] — no confirmada (n=3) |
| Armenia → Pereira | +17.2 % [+11.3 %; +23.4 %] — confirmada (n=3) |
| Pereira → Armenia | +17.6 % [+13.2 %; +22.5 %] — confirmada (n=3) |

### H5. Vacaciones de mitad de año

| Ruta | Vacaciones de mitad de año vs mayo |
|---|---|
| Bogotá → Girardot | +114.5 % [+61.0 %; +179.6 %] — confirmada (n=2) |
| Girardot → Bogotá | +72.4 % [+44.4 %; +107.8 %] — confirmada (n=2) |
| Bogotá → Villavicencio | +45.2 % [+30.2 %; +61.4 %] — confirmada (n=2) |
| Villavicencio → Bogotá | +67.9 % [+43.2 %; +92.0 %] — confirmada (n=2) |
| Duitama → Sogamoso | +3.0 % [-3.6 %; +11.5 %] — no confirmada (n=2) |
| Sogamoso → Duitama | +10.4 % [+2.4 %; +22.0 %] — confirmada (n=2) |
| Pasto → Ipiales | +4.2 % [-1.2 %; +10.1 %] — no confirmada (n=2) |
| Ipiales → Pasto | +3.5 % [-3.5 %; +10.6 %] — no confirmada (n=2) |
| Armenia → Pereira | +16.8 % [+6.9 %; +26.9 %] — confirmada (n=2) |
| Pereira → Armenia | +11.2 % [+2.9 %; +20.0 %] — confirmada (n=2) |

### H6. Recuperación pospandemia

| Ruta | Media anual 2023 vs 2021 (y pendiente MA365 > 0) | Media anual 2022 vs 2021 |
|---|---|---|
| Bogotá → Girardot | +46.6 % [+26.8 %; +68.1 %] — confirmada (n=3) | +39.5 % [+20.3 %; +62.1 %] — confirmada (n=3) |
| Girardot → Bogotá | +47.7 % [+37.3 %; +59.2 %] — confirmada (n=3) | +49.3 % [+38.8 %; +60.2 %] — confirmada (n=3) |
| Bogotá → Villavicencio | +91.7 % [+77.4 %; +106.5 %] — confirmada (n=3) | +99.6 % [+85.2 %; +115.1 %] — confirmada (n=3) |
| Villavicencio → Bogotá | +71.0 % [+60.0 %; +83.3 %] — confirmada (n=3) | +62.3 % [+51.4 %; +73.6 %] — confirmada (n=3) |
| Duitama → Sogamoso | +49.7 % [+44.3 %; +55.1 %] — confirmada (n=3) | +47.9 % [+43.3 %; +52.8 %] — confirmada (n=3) |
| Sogamoso → Duitama | +48.6 % [+45.1 %; +52.4 %] — confirmada (n=3) | +33.1 % [+30.3 %; +36.3 %] — confirmada (n=3) |
| Pasto → Ipiales | +71.4 % [+67.8 %; +75.1 %] — confirmada (n=3) | +60.0 % [+56.6 %; +63.3 %] — confirmada (n=3) |
| Ipiales → Pasto | +112.2 % [+108.0 %; +116.5 %] — confirmada (n=3) | +75.4 % [+71.9 %; +79.1 %] — confirmada (n=3) |
| Armenia → Pereira | +14.8 % [+11.4 %; +18.0 %] — confirmada (n=3) | +20.8 % [+17.3 %; +24.2 %] — confirmada (n=3) |
| Pereira → Armenia | +32.5 % [+29.4 %; +36.3 %] — confirmada (n=3) | +27.8 % [+24.3 %; +31.5 %] — confirmada (n=3) |

### H7. Asimetría ida/vuelta

| Ruta | log(sentido A / sentido B) |
|---|---|
| Bogotá → Girardot vs Girardot → Bogotá | -0.46 [-0.52; -0.41] (cociente 0.63) — confirmada (n=1064) |
| Bogotá → Villavicencio vs Villavicencio → Bogotá | -0.84 [-0.88; -0.80] (cociente 0.43) — confirmada (n=1060) |
| Duitama → Sogamoso vs Sogamoso → Duitama | +0.31 [+0.29; +0.33] (cociente 1.36) — confirmada (n=1064) |
| Pasto → Ipiales vs Ipiales → Pasto | +0.03 [+0.02; +0.05] (cociente 1.03) — confirmada (n=1064) |
| Armenia → Pereira vs Pereira → Armenia | -0.62 [-0.63; -0.61] (cociente 0.54) — confirmada (n=1064) |

### Detalle H1: perfil por día (demanda / media semanal)

| Ruta | Lun | Mar | Mié | Jue | Vie | Sáb | Dom | Semanas |
|---|---|---|---|---|---|---|---|---|
| Bogotá → Girardot | 0.81 | 0.77 | 0.77 | 0.86 | 1.40 | 1.51 | 0.87 | 150 |
| Girardot → Bogotá | 1.29 | 0.95 | 0.81 | 0.82 | 0.96 | 0.93 | 1.25 | 150 |
| Bogotá → Villavicencio | 1.00 | 0.97 | 0.93 | 0.92 | 1.18 | 1.10 | 0.90 | 150 |
| Villavicencio → Bogotá | 1.13 | 0.97 | 0.93 | 0.92 | 1.03 | 0.94 | 1.08 | 148 |
| Duitama → Sogamoso | 1.01 | 1.09 | 1.07 | 1.08 | 1.09 | 0.92 | 0.73 | 150 |
| Sogamoso → Duitama | 1.04 | 1.07 | 1.02 | 1.01 | 1.05 | 0.98 | 0.83 | 150 |
| Pasto → Ipiales | 0.94 | 0.91 | 0.93 | 0.94 | 1.20 | 1.20 | 0.87 | 150 |
| Ipiales → Pasto | 1.12 | 0.99 | 0.94 | 0.97 | 1.12 | 1.03 | 0.84 | 150 |
| Armenia → Pereira | 1.05 | 0.89 | 0.85 | 0.86 | 1.04 | 1.17 | 1.14 | 150 |
| Pereira → Armenia | 1.01 | 0.90 | 0.86 | 0.89 | 1.06 | 1.21 | 1.06 | 150 |

### Detalle H4 y H5 por año (efecto puntual; días del grupo A / días del grupo B)

| Hipótesis | Ruta | Año | Efecto | Días A/B |
|---|---|---|---|---|
| H4 | Bogotá → Girardot | 2021 | +91.5 % | 32/30 |
| H4 | Bogotá → Girardot | 2022 | +83.3 % | 32/30 |
| H4 | Bogotá → Girardot | 2023 | +120.9 % | 17/30 |
| H4 | Girardot → Bogotá | 2021 | +40.8 % | 32/30 |
| H4 | Girardot → Bogotá | 2022 | +38.2 % | 32/30 |
| H4 | Girardot → Bogotá | 2023 | +10.9 % | 17/30 |
| H4 | Bogotá → Villavicencio | 2021 | +76.5 % | 32/30 |
| H4 | Bogotá → Villavicencio | 2022 | +51.8 % | 32/30 |
| H4 | Bogotá → Villavicencio | 2023 | +47.5 % | 17/30 |
| H4 | Villavicencio → Bogotá | 2021 | +49.0 % | 32/30 |
| H4 | Villavicencio → Bogotá | 2022 | +22.5 % | 32/30 |
| H4 | Villavicencio → Bogotá | 2023 | -0.6 % | 17/30 |
| H4 | Duitama → Sogamoso | 2021 | +6.0 % | 32/30 |
| H4 | Duitama → Sogamoso | 2022 | -3.1 % | 32/30 |
| H4 | Duitama → Sogamoso | 2023 | -1.8 % | 17/30 |
| H4 | Sogamoso → Duitama | 2021 | +7.2 % | 32/30 |
| H4 | Sogamoso → Duitama | 2022 | +5.2 % | 32/30 |
| H4 | Sogamoso → Duitama | 2023 | -0.2 % | 17/30 |
| H4 | Pasto → Ipiales | 2021 | +14.1 % | 32/30 |
| H4 | Pasto → Ipiales | 2022 | +1.8 % | 32/30 |
| H4 | Pasto → Ipiales | 2023 | +4.6 % | 17/30 |
| H4 | Ipiales → Pasto | 2021 | +14.4 % | 32/30 |
| H4 | Ipiales → Pasto | 2022 | +3.8 % | 32/30 |
| H4 | Ipiales → Pasto | 2023 | -9.0 % | 17/30 |
| H4 | Armenia → Pereira | 2021 | +19.2 % | 32/30 |
| H4 | Armenia → Pereira | 2022 | +18.1 % | 32/30 |
| H4 | Armenia → Pereira | 2023 | +14.2 % | 17/30 |
| H4 | Pereira → Armenia | 2021 | +17.5 % | 32/30 |
| H4 | Pereira → Armenia | 2022 | +16.2 % | 32/30 |
| H4 | Pereira → Armenia | 2023 | +19.2 % | 17/30 |
| H5 | Bogotá → Girardot | 2022 | +111.9 % | 31/31 |
| H5 | Bogotá → Girardot | 2023 | +117.1 % | 31/31 |
| H5 | Girardot → Bogotá | 2022 | +42.8 % | 31/31 |
| H5 | Girardot → Bogotá | 2023 | +102.0 % | 31/31 |
| H5 | Bogotá → Villavicencio | 2022 | +44.7 % | 31/31 |
| H5 | Bogotá → Villavicencio | 2023 | +45.8 % | 31/31 |
| H5 | Villavicencio → Bogotá | 2022 | +104.6 % | 31/31 |
| H5 | Villavicencio → Bogotá | 2023 | +31.1 % | 31/31 |
| H5 | Duitama → Sogamoso | 2022 | -0.2 % | 31/31 |
| H5 | Duitama → Sogamoso | 2023 | +6.1 % | 31/31 |
| H5 | Sogamoso → Duitama | 2022 | +3.2 % | 31/31 |
| H5 | Sogamoso → Duitama | 2023 | +17.6 % | 31/31 |
| H5 | Pasto → Ipiales | 2022 | +1.1 % | 31/31 |
| H5 | Pasto → Ipiales | 2023 | +7.2 % | 31/31 |
| H5 | Ipiales → Pasto | 2022 | +5.6 % | 31/31 |
| H5 | Ipiales → Pasto | 2023 | +1.4 % | 31/31 |
| H5 | Armenia → Pereira | 2022 | +13.4 % | 31/31 |
| H5 | Armenia → Pereira | 2023 | +20.2 % | 31/31 |
| H5 | Pereira → Armenia | 2022 | +9.0 % | 31/31 |
| H5 | Pereira → Armenia | 2023 | +13.4 % | 31/31 |

### Detalle H6: media anual (meses comunes) y pendiente

| Ruta | Media 2021 | Media 2022 | Media 2023 | Pendiente MA365 (%/año) |
|---|---|---|---|---|
| Bogotá → Girardot | 776 | 1.083 | 1.138 | +15.8 |
| Girardot → Bogotá | 1.196 | 1.785 | 1.766 | +14.5 |
| Bogotá → Villavicencio | 640 | 1.277 | 1.226 | +31.4 |
| Villavicencio → Bogotá | 1.687 | 2.738 | 2.884 | +35.6 |
| Duitama → Sogamoso | 1.199 | 1.773 | 1.795 | +18.1 |
| Sogamoso → Duitama | 923 | 1.229 | 1.372 | +19.0 |
| Pasto → Ipiales | 1.004 | 1.605 | 1.720 | +26.0 |
| Ipiales → Pasto | 858 | 1.504 | 1.820 | +38.5 |
| Armenia → Pereira | 1.042 | 1.259 | 1.196 | +6.4 |
| Pereira → Armenia | 1.799 | 2.300 | 2.385 | +12.4 |

Meses comunes a todos los años (con al menos 15 días válidos): 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12.

## Conclusiones (generadas a partir de los resultados)

- **H1 — H1a: difiere entre días (amplitud del perfil)**: veredicto **confirmada** (10 de 10 rutas con IC que lo respalda; entre las confirmadas, 10 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +32.3 % (rango +20.6 % a +74.2 %).
- **H1 — H1b: viernes y domingo más altos**: veredicto **mixta** (2 de 10 rutas con IC que lo respalda; entre las confirmadas, 2 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +4.7 % (rango -9.0 % a +13.4 %).
- **H2 — H2a: lunes festivo**: veredicto **mixta** (5 de 10 rutas con IC que lo respalda; entre las confirmadas, 5 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +2.8 % (rango -33.5 % a +118.4 %).
- **H2 — H2b: viernes víspera de puente**: veredicto **mixta** (7 de 10 rutas con IC que lo respalda; entre las confirmadas, 7 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +8.1 % (rango +0.3 % a +59.6 %).
- **H3 — Semana Santa completa**: veredicto **mixta** (7 de 10 rutas con IC que lo respalda; entre las confirmadas, 6 con efecto positivo y 1 negativo). Efecto mediano entre rutas: +20.4 % (rango -17.0 % a +152.0 %).
- **H3 — Jueves y Viernes Santo**: veredicto **mixta** (3 de 10 rutas con IC que lo respalda; entre las confirmadas, 1 con efecto positivo y 2 negativo). Efecto mediano entre rutas: -1.7 % (rango -74.0 % a +211.3 %).
- **H3 — Domingo de Resurrección**: veredicto **mixta** (9 de 10 rutas con IC que lo respalda; entre las confirmadas, 9 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +45.5 % (rango +10.1 % a +187.7 %).
- **H4 — Temporada 15-dic a 15-ene vs noviembre**: veredicto **mixta** (7 de 10 rutas con IC que lo respalda; entre las confirmadas, 7 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +17.4 % (rango +0.4 % a +98.6 %).
- **H5 — Vacaciones de mitad de año vs mayo**: veredicto **mixta** (7 de 10 rutas con IC que lo respalda; entre las confirmadas, 7 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +14.0 % (rango +3.0 % a +114.5 %).
- **H6 — Media anual 2023 vs 2021 (y pendiente MA365 > 0)**: veredicto **confirmada** (10 de 10 rutas con IC que lo respalda; entre las confirmadas, 10 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +49.2 % (rango +14.8 % a +112.2 %).
- **H6 — Media anual 2022 vs 2021**: veredicto **confirmada** (10 de 10 rutas con IC que lo respalda; entre las confirmadas, 10 con efecto positivo y 0 negativo). Efecto mediano entre rutas: +48.6 % (rango +20.8 % a +99.6 %).
- **H7 — log(sentido A / sentido B)**: veredicto **confirmada** (5 de 5 rutas con IC que lo respalda; entre los confirmados, el sentido A es mayor en 2 y el B en 3). Efecto mediano entre rutas: -0.46 (rango -0.84 a +0.31).

Pendiente de la media móvil de 365 días: positiva en 10 de 10 rutas (Bogotá → Girardot +15.8 %/año; Girardot → Bogotá +14.5 %/año; Bogotá → Villavicencio +31.4 %/año; Villavicencio → Bogotá +35.6 %/año; Duitama → Sogamoso +18.1 %/año; Sogamoso → Duitama +19.0 %/año; Pasto → Ipiales +26.0 %/año; Ipiales → Pasto +38.5 %/año; Armenia → Pereira +6.4 %/año; Pereira → Armenia +12.4 %/año).

Asimetría por par en H7 (log del cociente A/B; sentido mayor): Bogotá → Girardot / Girardot → Bogotá = -0.46 [-0.52; -0.41] (cociente 0.63; mayor: Girardot → Bogotá; n = 1064 días); Bogotá → Villavicencio / Villavicencio → Bogotá = -0.84 [-0.88; -0.80] (cociente 0.43; mayor: Villavicencio → Bogotá; n = 1060 días); Duitama → Sogamoso / Sogamoso → Duitama = +0.31 [+0.29; +0.33] (cociente 1.36; mayor: Duitama → Sogamoso; n = 1064 días); Pasto → Ipiales / Ipiales → Pasto = +0.03 [+0.02; +0.05] (cociente 1.03; mayor: Pasto → Ipiales; n = 1064 días); Armenia → Pereira / Pereira → Armenia = -0.62 [-0.63; -0.61] (cociente 0.54; mayor: Pereira → Armenia; n = 1064 días).

## Limitaciones y confusores

- **2021 es atípico**: la serie empieza durante la pandemia y mayo de 2021 aparece con reporte incompleto en la fuente (coincide con el paro nacional de ese mes, que es un confusor posible; no se afirma como causa). Esos días se excluyen, por lo que H5 pierde el año 2021 (no hay mayo de control) y H6 usa solo los meses comunes a los tres años.
- **Villavicencio → Bogotá (50001-11001), marzo de 2022**: la serie cae a casi cero entre el 13 y el 28 de marzo de 2022 (días 72 a 87 del año): el 13 de marzo hay 488 pasajeros (el 71 % de los despachos con cero pasajeros), del 14 al 28 de marzo los pasajeros diarios van de 0 a 32 (excepto los días sin registro, 17, 18, 19 y 21 de marzo) con entre 102 y 216 despachos diarios (salvo el 20, con 1) y 84 a 100 % de ellos con cero pasajeros, y el 29 de marzo se recupera (624 pasajeros; 1 228 el 30). El sentido contrario (11001-50001) es normal esos días (por ejemplo 882 a 1 379 pasajeros diarios), y otras rutas tampoco muestran caída. Como los despachos se siguen reportando con valores normales, lo más plausible es una falla de reporte de pasajeros en la fuente y no una caída de la demanda, pero **no hay evidencia en los datos para afirmarlo**: es una hipótesis por verificar (alternativas: cierre de la vía Bogotá–Villavicencio o suspensión del servicio, para las que no se cargó ninguna fuente). En las columnas de calidad solo `flag_prop_cero_alta` marca esos días; `flag_atipico` no marca ninguno y `periodo_incompleto` es falso, así que **siguen entrando como objetivo válido en el entrenamiento** (y bajan la escala por ruta del modelado) mientras no se decida excluirlos. Algo similar, con menos días, ocurre en otras rutas (días con más del 90 % de despachos con cero pasajeros: 11001-25307, 15238-15759, 15759-15238, 25307-11001 y 11001-50001).
- **Pocos eventos**: Semana Santa tiene 3 ocurrencias (2021-2023) y los festivos unas decenas; los IC de H2 y H3 no reflejan la incertidumbre entre años y son orientativos.
- **Fin de año 2023**: enero de 2024 no está en la fuente, así que la temporada 2023-24 solo cuenta con diciembre. Enero de 2021 no tiene noviembre de 2020 de comparación y no se usa.
- **Vacaciones de mitad de año**: el rango es un supuesto aproximado de la config (TODO: verificar por Secretaría de Educación); el resultado de H5 depende de ese rango.
- **H7 y reporte de terminales**: el cociente puede ser un artefacto de cómo reportan las terminales (la variable cuenta pasajeros despachados desde las terminales de origen de cada municipio; si una terminal grande registra más despachos propios, o parte de los pasajeros se reporta como tránsito o en otra empresa, el sentido queda sobre o subestimado), y no necesariamente de una mayor demanda real en un sentido.
- Los efectos son asociaciones descriptivas: no controlan simultáneamente por tendencia, clima ni orden público.

## Figuras

`figures/m1_perfil_dia_semana.png` (H1), `m1_efecto_festivos.png` (H2), `m1_semana_santa.png` (H3), `m1_perfil_anual.png` (H4, H5), `m1_tendencia_anual.png` (H6), `m1_asimetria_ida_vuelta.png` (H7) y `m1_descomposicion.png` (MSTL de la ruta Bogotá → Villavicencio; 31 días interpolados solo para esa figura).
