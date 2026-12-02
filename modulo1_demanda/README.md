# Módulo 1: pronóstico de demanda de pasajeros intermunicipales

Fase actual: obtención de datos, selección de rutas, series diarias, marcado de anomalías, reporte descriptivo,
calendario exógeno (festivos de Colombia), análisis descriptivo con hipótesis y marco de modelado (muestras, cinco modelos,
métricas, entrenamiento y demostración). La búsqueda de hiperparámetros (fase B2) está pendiente.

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
| `calendario.py` | Calendario exógeno 2021-2026 (`data/processed/m1_calendario.csv`) con festivos según la Ley 51 de 1983; reglas y fuentes en `configs/calendario.yaml`. |
| `eda.py` | Análisis descriptivo con hipótesis H1-H7 e IC bootstrap; escribe `resultados/eda_hipotesis.md`, `resultados/eda_hipotesis_detalle.csv` y 7 figuras `figures/m1_*.png`. |
| `preparar_datos.py` | Ejecuta descargar, construir_series, calendario y describir en orden (el EDA va aparte). |
| `datos_modelo.py` | Construcción de muestras (ventana, calendario futuro, rezago anual, máscara) con verificaciones de fuga. |
| `modelos.py` | Ingenuo estacional, Ridge, ETS, MLP, RNN (GRU/LSTM), pérdida y bucle de entrenamiento. |
| `metricas.py` | MAE, RMSE, MASE, cobertura P90 y pinball, con máscara; por ruta, bloque de horizonte y h. |
| `entrenar.py` | Entrena/evalúa un modelo y guarda modelo, predicciones, métricas e historia. |
| `demo.py` | Demostración en menos de 1 minuto (ingenuo, Ridge y MLP pequeño) con tabla y figura. |
| `comun.py` | Utilidades (configuración, rutas relativas a la raíz, cliente de la API con reintentos). |

## Calendario y análisis con hipótesis

```bash
python modulo1_demanda/src/eda.py --config modulo1_demanda/configs/datos.yaml   # requiere haber corrido preparar_datos.py
python -m pytest modulo1_demanda/tests                                          # pruebas del calendario
```

- **Festivos**: implementados desde la regla legal (sin la librería `holidays`). Fuente: Ley 51 de 1983, art. 1 (lista de
  festivos e inciso 2: traslado al lunes siguiente), consultada el 2026-11-30 en el Gestor Normativo de Función Pública
  (`https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954`); copia en `data/processed/fuentes/`. La URL del
  Senado respondió 404. Pascua: algoritmo de Meeus/Jones/Butcher. Los desfases de Jueves/Viernes Santo, Ascensión (+39 d),
  Corpus Christi (+60 d) y Sagrado Corazón (+68 d) son convención litúrgica, no están en el texto de la ley.
- **Receso escolar de octubre**: Decreto 1373 de 2007, art. 1 ("cinco (5) días de receso estudiantil en la semana inmediata
  anterior al día feriado en que se conmemora el descubrimiento de América"), consultado el 2026-11-30 en el Gestor Normativo
  (`https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=23889`; copia en `data/processed/fuentes/`; la copia PDF del
  Icfes respondió 404). Se modela como los 5 días hábiles (lunes a viernes) de la semana anterior al lunes festivo del 12 de octubre
  (2023: 9 al 13 de octubre); las fechas exactas las fija cada Secretaría de Educación.
- **Supuesto con TODO: verificar**: las vacaciones de mitad de año son un rango aproximado (15-jun a 15-jul) sin fuente.
- **H7** ya no supone una "ciudad grande": mide la asimetría entre los dos sentidos de un par (log del cociente con IC bootstrap).
- **EDA**: usa solo 2021-2023 (entrenamiento, validación y prueba), sin 2024-2026, y excluye días incompletos o sin registro.
  Parámetros (ruta de la descomposición MSTL, ventanas, remuestreos, semilla) en la sección `eda` de `configs/datos.yaml`.
  Hipótesis, método, resultados y limitaciones: `resultados/eda_hipotesis.md`.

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
| `m1_calendario.csv` | Una fila por día 2021-2026: día de la semana, festivo, puente, víspera, Semana Santa, temporadas, receso escolar y codificación cíclica. |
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

## Modelado (fase B1)

```bash
python modulo1_demanda/src/entrenar.py --modelo {ingenuo_estacional,lineal,ets,mlp,rnn}   # config por defecto
python modulo1_demanda/src/entrenar.py --modelo rnn --set rnn.celda=lstm --set entrenamiento.lr=0.0005 --etiqueta lstm1
python modulo1_demanda/src/demo.py                                                     # < 1 minuto
python -m pytest modulo1_demanda/tests
```

Todo parámetro está en `configs/modelos.yaml`; cualquiera se cambia sin editar archivos con `--config otra.yaml` y
`--set clave.sub=valor` (repetible), también en `demo.py`. Salidas por modelo y etiqueta: `models/<modelo>_<etiqueta>.pt` y `.json`
(config, escalas s_r, parámetros entrenables, época elegida, tiempos), `resultados/predicciones_*.csv`, `metricas_*.json` e
`historia_*.json` (pérdidas por época, redes). Semilla fija en la config (`semilla`), con `torch.use_deterministic_algorithms(True)`:
dos corridas con la misma config dan las mismas métricas. Utilidades compartidas en `common/` (reproducibilidad, configuración).

### Diseño

- **Regla de información**: el origen t es el fin del día t y para pronosticar t+1...t+30 solo se usa la historia hasta t y el
  calendario futuro (determinista). Entradas: ventana de L=28 días de y/s_r con bandera de imputado, calendario de esos días,
  calendario de los 30 días futuros, rezago anual y[t+h-364]/s_r con bandera de disponibilidad (0 si cae en 2024 o en un mes
  incompleto) y la ruta. `construir_muestras` verifica con `assert` que ninguna entrada tiene fecha > t y que ningún objetivo cae
  fuera de su partición (más pruebas en `tests/test_datos_modelo.py`).
- **Escala**: s_r = media de y en entrenamiento (2021-2022, días válidos). Las redes trabajan en unidades de s_r.
- **Faltantes**: en las entradas se interpolan huecos de hasta 7 días y el resto se copia del mismo día de la semana anterior; si
  la interpolación necesitara un dato posterior a t se usa la copia (así la imputación es causal). En los objetivos nunca se imputa:
  una máscara (días sin registro o de periodo incompleto) los excluye de la pérdida y de las métricas.
- **Orígenes**: entrenamiento, todos los días con 28 días de historia y 30 objetivos dentro de 2021-2022; validación y pruebas, cada 7
  días con los 30 objetivos dentro de la partición (la historia puede venir de particiones anteriores). En la prueba fuera de tiempo
  (2025-01 a 2026-03) se saltan los orígenes cuya ventana toca un mes incompleto (diciembre de 2024 y 2025). Los modelos no se
  reentrenan para esa prueba.
- **Modelo global**: un solo modelo para las 10 rutas (ruta como one-hot en Ridge y embedding en las redes). Hay pocas series con
  patrones compartidos (día de la semana, festivos, temporadas) y un modelo global dispone de ~10 veces más muestras por parámetro.
- **Modelos**: (1) ingenuo estacional ŷ[t+h]=y[t+h-7k], k=ceil(h/7); (2) Ridge multisalida sobre las mismas entradas aplanadas (alpha
  elegido en validación; mínimos cuadrados con peso 0 en objetivos enmascarados; ŷ recortado a >= 0); (3) Holt-Winters de statsmodels
  por ruta y origen sobre los últimos N días (si la ventana toca un mes incompleto se recorta; con menos de 28 días de historia real
  se usa el ingenuo); (4) MLP con entradas concatenadas y embedding de ruta; (5) RNN (GRU o LSTM, 1 o 2 capas, dropout entre capas)
  como codificador de la ventana y decodificador directo: para cada h un MLP compartido recibe [estado, h, calendario de t+h, rezago
  anual, ruta].
- **Salidas y pérdida de las redes**: μ = s_r·softplus(a), q90 = μ + s_r·softplus(b) (q90 ≥ μ). Pérdida = NLL de Poisson
  normalizada (media de (μ - y·log μ)/s_r, constante omitida) + λ·pinball_0.9 sobre y/s_r, solo en objetivos válidos
  (`perdida.puntual: mse` usa error cuadrático de y/s_r para comparar). Adam/AdamW, recorte de gradiente, parada temprana por la
  pérdida de validación con restauración de los mejores pesos.
- **Cuantil de las líneas base**: q90 = ŷ + percentil 90 de los residuos de VALIDACIÓN por ruta y bloque de horizonte (1-7, 8-14,
  15-30). Es un cuantil empírico calibrado en validación, no en prueba (por eso la cobertura en validación es ~90 % por
  construcción y solo en prueba es una verificación real).
- **Métricas** (`metricas.py`): MAE, RMSE, MASE (escala = MAE dentro de muestra del ingenuo con rezago 7 en entrenamiento por ruta;
  MASE agregada = media de las rutas), cobertura del P90 y pinball 0.9 (también escalada por s_r). Por ruta, agregadas, por bloque de
  horizonte y por cada h.

### Advertencias de los datos

- Villavicencio → Bogotá (50001-11001) tiene ~16 días de marzo de 2022 con pasajeros casi nulos y despachos normales (ver
  `resultados/eda_hipotesis.md`). Esos días **no están enmascarados**, así que son objetivos válidos en el entrenamiento y bajan
  s_r de esa ruta. Decisión pendiente.
- Las métricas de la prueba fuera de tiempo son bastante peores y los modelos no reentrenados se descalibran (cobertura del P90 de
  50 % a 87 %), posiblemente por un cambio de nivel respecto de 2021-2023 (no verificado); no hay datos de 2024 para reajustar.

## Fase B2: búsqueda, semillas y comparación

```bash
python modulo1_demanda/src/experimento.py                      # todo: base -> rezago -> búsqueda -> finales -> semillas -> ablación -> figuras
python modulo1_demanda/src/experimento.py --modelos mlp --pasos busqueda semillas --set busqueda.presupuesto.mlp=10
python modulo1_demanda/src/buscar.py --modelo rnn              # búsqueda de una familia
python modulo1_demanda/src/semillas.py --modelo mlp            # 30 semillas con configs/mejor_mlp.yaml
python modulo1_demanda/src/ablaciones.py --que {perdida,rezago}
python modulo1_demanda/src/figuras.py ; python modulo1_demanda/src/reporte.py
```

Resultados en `resultados/comparacion_modelos.md` (tablas generadas desde los números), figuras `figures/m1_*.png`, búsquedas en
`resultados/busqueda_<modelo>.csv`, presupuesto en `resultados/presupuesto_busqueda.json`, mejores configs en
`configs/mejor_<modelo>.yaml` (config completa, se usa con `--config`), semillas en `resultados/semillas_<modelo>.csv` y
modelos finales en `models/<modelo>_final.pt`/`.json`. Registro de la corrida: `resultados/log_experimento.txt`.

Cambios de diseño de esta fase:
- **Anomalías enmascaradas** (`muestras.enmascarar_anomalias: [flag_prop_cero_alta, flag_cero_pasajeros]`): despachos normales con más
  del 50 % de ellos en cero pasajeros indican una falla de reporte (caso Villavicencio → Bogotá, 14-28 de marzo de 2022), no demanda.
  Esos días no son objetivo válido (pérdida, métricas, s_r y escala del MASE), y en las entradas se tratan como faltantes (imputación
  causal + bandera). Conteos por ruta y partición: `resultados/enmascarados_anomalias.csv`.
- **Rezago anual**: `muestras.usar_rezago_anual` y `entrenamiento.prob_ocultar_rezago_anual` (oculta al azar el rezago de una muestra
  durante el entrenamiento, con valor 0 y bandera 0). Ver el experimento en `comparacion_modelos.md`.
- **Orígenes diarios** (`paso_origen: 1`) en validación y pruebas para todos los modelos; la demo usa paso 7. En la prueba fuera de
  tiempo los orígenes omitidos se deciden con una ventana fija (`ventana_chequeo_incompleto: 56`), igual para todos los modelos.
- **Sesgo medio** (ŷ − y) en las métricas.
- **Búsqueda**: aleatoria (Bergstra y Bengio, 2012, JMLR 13, 281-305) para mlp y rnn, rejilla para Ridge (alpha) y ETS; objetivo = MASE
  medio en validación; una sola semilla de entrenamiento por configuración (la elección tiene ruido de semilla). Procesos en paralelo
  (`paralelo.n_procesos`, 1 hilo de torch cada uno).
- **Modelo final de las redes**: la semilla con la mediana del MASE de validación (no se mira la prueba).
- Las líneas base son deterministas: una sola corrida con su mejor config.

## Fase C: preguntas de negocio

```bash
python modulo1_demanda/src/negocio.py
python modulo1_demanda/src/negocio.py --set ocupacion_objetivo=0.7 --set planeacion.cuantil=puntual --set horas_operacion=18
```

`negocio.py` no reentrena: usa `resultados/predicciones_<modelo>_final.csv` y `configs/operacion.yaml` (capacidad por clase de
vehículo, ocupación objetivo, horas de operación, tiempos de viaje, jornada, ausentismo y costos; todos son supuestos salvo donde
se cita una norma). El modelo de dimensionamiento está en `src/operacion.py`. Salidas: `resultados/negocio.md` y `negocio.json`
(flota, conductores, sensibilidad, valor del pronóstico y temporada alta), `resultados/dimensionamiento_30dias.csv`,
`resultados/pronostico_app.csv` (lo lee la aplicación) y las figuras `m1_flota_conductores.png`, `m1_sensibilidad_flota.png` y
`m1_valor_pronostico.png`.

La búsqueda de la RNN se hizo con `--set entrenamiento.epocas_max=40 --set entrenamiento.paciencia=6` (30 configuraciones);
con los valores por defecto (200 épocas) no terminaba en un tiempo razonable. La del MLP usó los valores por defecto.
