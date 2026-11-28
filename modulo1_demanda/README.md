# Módulo 1: pronóstico de demanda de pasajeros intermunicipales

Parte básica: obtención de datos, selección de rutas, series diarias, marcado de anomalías y reporte descriptivo.
Todavía no incluye modelos, calendario de festivos ni análisis de hipótesis.

## Comando único

```bash
python modulo1_demanda/src/preparar_datos.py --config modulo1_demanda/configs/datos.yaml
# reutilizar lo ya descargado (sin consultar la API):
python modulo1_demanda/src/preparar_datos.py --config modulo1_demanda/configs/datos.yaml --sin-descarga
```

Todos los parámetros (periodo, tipos de despacho, número de pares, rutas manuales, umbrales de anomalías, tiempos
de espera de la API) están en `configs/datos.yaml`. Opcional: variable de entorno `SOCRATA_APP_TOKEN` con un token
de aplicación de datos.gov.co (nunca se escribe en archivos).

## Scripts (`src/`)

| Script | Qué hace |
|---|---|
| `descargar.py` | Consultas agregadas a la API; guarda metadatos, resumen de calidad, resumen por ruta, selección de rutas, datos diarios y DIVIPOLA. |
| `rutas.py` | Lógica de selección de pares ida/vuelta. |
| `construir_series.py` | Series ruta-día con calendario completo y banderas de anomalía. |
| `describir.py` | `resultados/resumen_datos.md` y figuras en `figures/`. |
| `preparar_datos.py` | Ejecuta los tres anteriores en orden. |
| `comun.py` | Utilidades (configuración, rutas relativas a la raíz, cliente de la API con reintentos). |

## Origen de los datos

- Conjunto principal: «Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por
  carretera», Superintendencia de Transporte, datos.gov.co, id `eh75-8ah6`, licencia CC BY-SA 4.0. El metadato
  completo (diccionario de variables) queda en `data/processed/metadata_eh75-8ah6.json`, con la fecha de descarga.
- Tiene unos 49 millones de filas, por lo que no se descarga crudo: se consulta la API SoQL
  (`/resource/eh75-8ah6.json`) con consultas agregadas en el servidor (`$select`, `$where`, `$group`, `$order`,
  paginadas con `$limit`/`$offset`). Si una consulta agota el tiempo se divide por año.
- DIVIPOLA (nombres de municipios): datos.gov.co id `gdxc-w37w`, «DIVIPOLA- Códigos municipios», atribuida al DANE
  según sus metadatos (`data/processed/metadata_gdxc-w37w.json`).
- Los datos crudos de las consultas diarias van a `data/raw/` (no versionado); lo procesado, a `data/processed/`.
  La fecha de descarga queda en `data/processed/m1_periodo.json`.

## Archivos de salida (`data/processed/`)

| Archivo | Contenido |
|---|---|
| `m1_calidad_dataset.json` | Resumen de calidad del dataset completo (filas, fechas, ceros, distribución de categorías, longitudes de códigos). |
| `m1_resumen_rutas.csv` | Por ruta (origen, destino) en el periodo: pasajeros, despachos, registros, fecha mínima y máxima. |
| `m1_rutas_seleccionadas.csv` | Rutas elegidas, con su par ida/vuelta y pasajeros. |
| `m1_periodo.json` | Periodo resuelto, tipos de despacho, rutas, meses incompletos, fecha de descarga. |
| `m1_cobertura_mensual.csv` | Filas y pasajeros nacionales por mes (dataset completo desde la fecha de inicio), umbral de filas y marca `incompleto`. |
| `m1_diario_detalle.csv` | Diario por ruta x tipo_despacho x clase_vehiculo x nivel_servicio (despachos, pasajeros, registros y conteo de registros con cero pasajeros). |
| `m1_series_diarias.csv` | Serie final ruta-día (ver columnas abajo). |
| `divipola_municipios.csv` | Código y nombre de municipio y departamento. |

### Columnas de `m1_series_diarias.csv`

| Columna | Descripción |
|---|---|
| `fecha` | Día calendario. |
| `origen`, `destino`, `ruta_id` | Códigos DIVIPOLA de origen y destino; `ruta_id` = `origen-destino`. |
| `nombre_origen`, `nombre_destino` | Nombres de municipio (DIVIPOLA). |
| `pasajeros`, `despachos` | Suma del día en la ruta (todas las terminales, clases y niveles). NaN si no hay registro. |
| `registros` | Número de filas del dataset original agregadas ese día (0 si no hay registro). |
| `registros_cero_pasajeros`, `despachos_cero_pasajeros` | Filas con despachos > 0 y pasajeros = 0, y los despachos de esas filas. |
| `prop_despachos_cero` | `despachos_cero_pasajeros` / `despachos` del día (NaN si no hay despachos). |
| `dia_sin_registro` | Verdadero si la ruta no tiene ninguna fila ese día (en meses completos). |
| `particion` | Partición temporal del día (ver abajo). |
| `periodo_incompleto` | Verdadero si el día pertenece a un mes con reporte incompleto en la fuente (ver abajo). |
| `flag_cero_pasajeros` | Toda la ruta-día en cero: despachos > 0 y pasajeros = 0. |
| `flag_prop_cero_alta` | `prop_despachos_cero` mayor que `umbral_prop_cero` (por defecto 0,5). |
| `flag_ocupacion_imposible` | pasajeros/despachos mayor que el umbral de la config (por defecto 60; provisional, se calibrará con la capacidad de los vehículos). |
| `flag_atipico` | `puntaje_robusto` mayor que el umbral (por defecto 5). |
| `puntaje_robusto` | \|x − mediana móvil\| / (1,4826 · MAD_ef), MAD_ef = max(MAD, `piso_mad_frac` · mediana móvil, 1); ventana centrada (28 días). Solo en días con dato; los días de `periodo_incompleto` no entran a la ventana. NaN si hay pocos datos. |

El 13 % de las filas de la fuente son despachos con cero pasajeros, por lo que "algún registro en cero" marcaba la mayoría de
los días; por eso la bandera exige que toda la ruta-día esté en cero y se añade la proporción como bandera aparte.

## Periodos con reporte incompleto

La fuente tiene meses con muy pocas filas (por ejemplo, casi todo 2024, diciembre de 2025 y abril de 2026), no advertidos en
su descripción. Se detectan a partir de los datos: `descargar.py` consulta las filas y pasajeros nacionales por mes
(`m1_cobertura_mensual.csv`) y marca como incompleto el mes con menos filas que `umbral_cobertura_mensual` (0,5) por la
mediana mensual de filas. Esos días quedan marcados con `periodo_incompleto`, no se usan para el puntaje robusto y se sombrean
en gris en `m1_series_rutas.png`; `m1_cobertura_mensual.png` muestra la cobertura. Dentro de los meses completos, un día sin
registros sigue marcado con `dia_sin_registro`. La lista de meses incompletos está en `resultados/resumen_datos.md`.

## Partición temporal

Definida en `configs/datos.yaml` (sección `particion`) y asignada por `comun.asignar_particion`, que valida que las
particiones estén ordenadas y no se traslapen. La serie diaria tiene la columna `particion`.

| Partición | Fechas |
|---|---|
| `entrenamiento` | 2021-01-01 a 2022-12-31 |
| `validacion` | 2023-01-01 a 2023-06-30 |
| `prueba` | 2023-07-01 a 2023-12-31 (incluye la temporada alta de fin de año) |
| `prueba_fuera_de_tiempo` | 2025-01-01 a 2026-03-31 (segunda verificación posterior al hueco de 2024) |
| `pronostico_app` | los `horizonte_dias` (30) días siguientes a la fecha final del periodo (2026-04-01 a 2026-04-30); se calcula, no se escribe a mano |
| `sin_uso` | días fuera de toda partición (2024) |

Justificación: la fuente casi no tiene datos en 2024, así que ese año no se usa; el historial 2021-2023 es contiguo y permite
evaluación con origen móvil (rolling-origin); el conjunto de prueba contiene una temporada alta real; y la prueba fuera de
tiempo comprueba el modelo después del hueco. Los días de `pronostico_app` quedan después del fin de la serie, por lo que no
aparecen en `m1_series_diarias.csv`.

## Decisiones de diseño

1. **Ruta = par (origen, destino) de municipios**, sumando todas las terminales de cada municipio; cada sentido es una
   serie distinta. Evita depender de terminales individuales, que pueden abrir o cerrar.
2. **Variable objetivo: pasajeros por ruta y día con `tipo_despacho = ORIGEN`** (configurable). El enunciado se centra en
   pasajeros que abordan en la terminal de origen; los de tránsito se registran en terminales intermedias.
3. **Periodo**: desde 2021-01-01 (la descripción del dataset dice que hay datos desde esa fecha) hasta el último día del
   último mes **completo** según la cobertura mensual (regla de la sección anterior), salvo fecha explícita en la config
   (`periodo.fecha_fin`). Evita el último mes parcial y las fechas erróneas (por ejemplo, 6202).
4. **Selección**: pares ida/vuelta (ambos sentidos existen), ordenados por pasajeros totales de ambos sentidos, con datos en
   el primer y último mes del periodo en ambos sentidos; se toman los `top_n_pares` (5 pares = 10 series). Una lista de
   `rutas_manuales` en la config reemplaza la selección automática.
5. **Días sin registro**: se completa el calendario y `pasajeros` queda en NaN (no 0), con `dia_sin_registro`. Un día sin
   dato no equivale a cero pasajeros; la imputación se decidirá después.
6. **Anomalías: solo se marcan, no se eliminan** (ruta-día en cero, proporción alta de despachos en cero, ocupación imposible y atípico por puntaje
   robusto con mediana y MAD móviles). Los umbrales son provisionales y se revisarán.
