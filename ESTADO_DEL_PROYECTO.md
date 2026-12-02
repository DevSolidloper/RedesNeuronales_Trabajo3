# Estado del proyecto y guía para continuar

> Documento de traspaso para retomar el trabajo con otra persona o con otro agente de IA.
> Última actualización: 2026-12-01. El trabajo se detuvo a mitad de la **fase B2 del Módulo 1** y de la **fase 2a (diagnóstico) del Módulo 2**.
> Léelo completo antes de ejecutar nada. Las secciones 5 y 6 dicen qué está terminado, qué quedó a medias y qué sigue.

---

## 0. Actualización del 1 de diciembre de 2026 (noche): estado real

**Las secciones 5 y 6 de este documento quedaron desactualizadas.** Estado actual:

| Parte | Estado |
|---|---|
| Módulo 1 | ✅ Búsqueda de las 4 familias (RNN: 30 configuraciones con `epocas_max=40`), 30 semillas de MLP y RNN, ablación con 10 semillas, `comparacion_modelos.md`, figuras regeneradas y preguntas de negocio (`configs/operacion.yaml`, `src/operacion.py`, `src/negocio.py`, `resultados/negocio.md`). Pendiente: citar el artículo del CST sobre la jornada y verificar las fechas de los escalones de la Ley 2101. |
| Módulo 2 | ✅ Diagnóstico cerrado (no es error de código: los pesos cargan, la normalización coincide; el problema es de generalización entre sesiones). ✅ Búsqueda aleatoria de las dos redes (`src/buscar.py`), 30 semillas de cada una (`src/semillas.py`), referencia logística, evaluación final, política de alertas, Grad-CAM, curvas y arquitectura (`src/evaluar.py`, `src/inferencia.py`). La red preentrenada es MobileNetV3-Small con activaciones en caché (`src/transfer_cache.py`). |
| Módulo 3 | ✅ Completo (Juan José). Se añadieron 5 perfiles de ejemplo y el README. Los resultados no se distinguen del azar y así se reporta. |
| Aplicación | ✅ `streamlit run app/app.py`, tres pestañas completas. ❌ Falta publicarla y llenar `app/enlaces.yaml`. |
| Reporte | ✅ `reporte/informe_final.md` (se genera con `python reporte/ensamblar.py` desde `reporte/partes/`), con uso de IA (`reporte/uso_ia.md`) y cacería de la alucinación (`reporte/caceria_alucinacion.md`, siete hallazgos). ❌ Falta publicarlo como blog. |
| Videos | ❌ Pendientes. |

Probado en un clon limpio en otra máquina (macOS, Apple M1, Python 3.14.6): pasan las pruebas y corren las tres demos y la aplicación.

## 1. Contexto

- **Curso:** Redes neuronales y algoritmos bioinspirados, Universidad Nacional de Colombia, 2026-02. Trabajo 3: *Sistema inteligente integrado para pronóstico de demanda, seguridad vial y recomendación en una empresa de transporte*.
- **El enunciado (PDF) no está en el repositorio.** Conviene agregarlo como `docs/enunciado.pdf`. Requisitos clave que condicionan todo el trabajo:
  - **Comparación justa:**
    - mismos datos y particiones para todos los modelos de un módulo;
    - presupuesto de búsqueda explícito (configuraciones probadas y tiempo de cómputo por familia);
    - **30 semillas** por red final, reportando media, desviación estándar, mejor y peor;
    - número de parámetros entrenables de cada modelo.
  - **Ejecución:**
    - cada experimento principal se lanza con **un solo comando**;
    - los parámetros se cambian por CLI o config, sin editar código;
    - una **demo de cada módulo tarda menos de 2 minutos**;
    - los datos procesados y los modelos entrenados quedan en el repositorio y las figuras se regeneran desde el código.
  - **Figuras comunes por red final:** diagrama de arquitectura, curvas de aprendizaje con la parada temprana, resultados de la búsqueda y diagrama de caja de las 30 semillas. Cada módulo tiene además sus figuras mínimas propias.
  - **Reporte:**
    - formato de entrada de blog, con bibliografía APA 7 (toda referencia debe existir) y figuras y tablas numeradas y citadas;
    - fundamentación matemática;
    - secciones de ética, uso de IA y **«Cacería de la alucinación»**: ≥ 5 hallazgos, ≥ 1 por módulo, ≥ 3 categorías, cada uno con prompt literal, respuesta, sospecha, evidencia, corrección y lección.
  - **Aplicación web publicada:** integra los 3 módulos, usa modelos guardados y se levanta con un solo comando.
  - **Videos:** uno promocional y uno de contribución individual por integrante.
  - **Sustentación:** demo en vivo, modificación de un parámetro en vivo con predicción previa y preguntas individuales.

## 2. Forma de trabajo con IA (si continúa un agente)

- El orquestador piensa y decide. No lee ni edita archivos directamente: delega en dos subagentes.
  - **explorer** (modelo Haiku): solo lee y busca, y nunca modifica nada. Reporta hechos con `archivo:línea` y copia textualmente los fragmentos importantes.
  - **implementer** (modelo Sonnet): escribe y edita. Reglas:
    - hace solo lo pedido;
    - código y comentarios en español;
    - ningún parámetro va escrito en el código (todo en `configs/` o por `--set`);
    - semillas fijas;
    - nunca inventa versiones, referencias, normas ni códigos DIVIPOLA: los marca `TODO: verificar`;
    - no hace commits salvo que se pidan;
    - termina con un reporte de los archivos tocados y los resultados reales.
- Las definiciones de esos agentes estaban en `.claude/agents/`, pero **`.claude` está en `.gitignore`**, así que no viajan con el repositorio. Si se necesitan, se recrean con la descripción de arriba.
- **Respuestas al usuario siempre en español.**
- **Cuidado con la CPU compartida:** dos agentes entrenando a la vez sobrecargan la máquina, que tiene 8 núcleos y 16 hilos. Limita `torch.set_num_threads` y los workers (ver la sección 6).
- No reutilizar código del proyecto de otro equipo en `RNA-Trabajo-3-main/` (ver la sección 8).

## 3. Entorno

- **Python 3.14.5**, entorno `.venv` en la raíz. Versiones fijadas en `requirements.txt` (torch 2.15.0 **solo CPU**, torchvision 0.29.2, pandas 3.1.1, numpy 2.5.5, statsmodels 0.15.0, scikit-learn 1.9.1, pytest 9.2.0, etc.).
- **Máquina de desarrollo:** AMD Ryzen 7 7730U (8 núcleos y 16 hilos), 14 GB de RAM, **sin GPU NVIDIA**. Esto condiciona el Módulo 2 (sección 6).
- **Utilidades compartidas en `common/`:**
  - `reproducibilidad.py`: `fijar_semilla`, `contar_parametros` y `Cronometro`.
  - `configuracion.py`: `--config` y `--set clave.sub=valor`, repetible; exige que la clave exista.

## 4. Decisiones tomadas (con su justificación)

### Módulo 1: Pronóstico de demanda

- **Datos:** datos.gov.co, id `eh75-8ah6` (Superintendencia de Transporte), con 49.202.812 filas y 10 variables. Se agrega en el servidor con SoQL: no se descarga crudo.
- **Inconsistencias entre el diccionario y los datos** (se documentan en el reporte, `resultados/resumen_datos.md`):
  - `clase_vehiculo` se describe como "identificador numérico", pero los valores son texto.
  - `tipo_despacho` se describe con códigos 1/2, pero los valores son ORIGEN/TRANSITO.
  - `municipio_destino_ruta` se describe como "departamento", pero es un municipio.
  - `nivel_servicio` trae el valor "PREFERENCIAL DE LUJO", que no está documentado.
  - Las fechas van de 2019 a "6202".
  - **Huecos de reporte en la fuente:** casi todo 2024 (106 mil filas frente a ~12 M en un año normal; enero de 2024 no tiene ninguna), diciembre de 2025, abril de 2026 (solo hasta el día 6) y mayo de 2021 (42 % de lo normal). Mayo de 2021 coincide con el Paro Nacional; es una hipótesis **sin verificar**.
- **Ruta** = par de municipios DIVIPOLA de origen y destino, sumando todas las terminales. Cada sentido es una serie aparte. **Objetivo** = pasajeros por ruta y día, solo con `tipo_despacho = ORIGEN`.
- **Rutas:** los 5 pares de ida y vuelta con más pasajeros que tienen datos en el primer y en el último mes, es decir 10 series: Bogotá–Villavicencio (11001/50001), Armenia–Pereira (63001/66001), Pasto–Ipiales (52001/52356), Duitama–Sogamoso (15238/15759) y Bogotá–Girardot (11001/25307).
- **DIVIPOLA:** datos.gov.co `gdxc-w37w`, verificado como publicado por el DANE (corte del 30-dic-2024).
- **Partición** (decidida por el usuario; motivo: el hueco de 2024):

  | Partición | Periodo |
  |---|---|
  | Entrenamiento | 2021-01-01 → 2022-12-31 |
  | Validación | 2023-01-01 → 2023-06-30 |
  | **Prueba** | **2023-07-01 → 2023-12-31**, incluye la temporada alta de fin de año |
  | Prueba fuera de tiempo | 2025-01-01 → 2026-03-31 |
  | Pronóstico de la app | 2026-04-01 → 2026-04-30 |

  El año 2024 queda como `sin_uso`.
- **Anomalías:**
  - Días sin registro → NaN, no 0.
  - Banderas: `periodo_incompleto`, `flag_cero_pasajeros` (el día completo en 0 con despachos > 0), `flag_prop_cero_alta` (> 50 % de los despachos con 0 pasajeros), `flag_ocupacion_imposible` y `flag_atipico` (puntaje robusto con piso de MAD).
  - **Las banderas `flag_prop_cero_alta` y `flag_cero_pasajeros` enmascaran el objetivo** en la pérdida y en las métricas. En las entradas se tratan como faltantes. El caso típico es Villavicencio → Bogotá del 14 al 28 de marzo de 2022: despachos normales con casi 0 pasajeros, una falla de reporte.
- **Calendario** (`src/calendario.py`, `configs/calendario.yaml`), con fuentes guardadas en `data/processed/fuentes/`:
  - **Festivos:** desde la **Ley 51 de 1983** (Gestor Normativo de Función Pública, https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954). Ascensión, Corpus y Sagrado Corazón se calculan con desfases desde Pascua (+39, +60, +68) trasladados al lunes. Pascua con el algoritmo de Meeus/Jones/Butcher.
  - **Receso escolar de octubre:** **Decreto 1373 de 2007**, art. 1 (https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=23889). Son 5 días hábiles, de lunes a viernes, de la semana anterior al festivo del 12 de octubre.
  - **Vacaciones de mitad de año:** 15-jun a 15-jul. Es un **supuesto sin fuente** (`TODO: verificar`), porque cada secretaría de educación fija sus propias fechas.
- **Análisis descriptivo (H1–H7):** en `resultados/eda_hipotesis.md`.
  - El día de la semana y la recuperación pospandemia se confirman en las 10 series.
  - La asimetría entre sentidos se confirma en los 5 pares.
  - Festivos, Semana Santa, fin de año y vacaciones dan resultados mixtos según la ruta.
- **Diseño de los modelos** (`configs/modelos.yaml`):
  - **Pronóstico directo a 30 días desde el origen t.** Solo se usa la historia hasta t más el calendario futuro, que es determinista. Hay asserts que verifican que no haya fuga.
  - **Un modelo global para las 10 series**, con embedding de ruta y escala por ruta s_r (la media de entrenamiento).
  - **Modelos:** `ingenuo_estacional` (mismo día de la semana anterior), `lineal` (Ridge multisalida con las mismas entradas que el MLP), `ets` (Holt-Winters por ruta y por origen), `mlp` y `rnn` (LSTM o GRU, con codificador sobre la ventana y decodificador directo).
  - **Salidas de las redes:** μ = s_r·softplus(a) y q90 = μ + s_r·softplus(b).
  - **Pérdida:** NLL de Poisson escalada más λ·pinball(0,9). La opción `mse` existe para la ablación.
  - **P90 de las líneas base:** ŷ más el percentil 90 de los residuos de **validación** por ruta y por bloque de horizonte.
  - **Métricas:** MAE, RMSE, MASE (escala: ingenuo con rezago 7 dentro de la muestra), sesgo, cobertura del P90 y pinball. Se reportan por ruta, agregadas, por bloque (1–7, 8–14, 15–30) y por cada h.
  - **Orígenes diarios** (`paso_origen: 1`) en validación y prueba; la demo usa 7.
  - **Hipótesis abierta sobre el colapso del MLP en 2025:** el rezago anual (t+h−364) nunca está disponible en 2025, porque falta 2024. En el entrenamiento solo faltaba en 2021, un año de demanda baja, así que la bandera de disponibilidad puede estar actuando como un indicador de "estamos en 2021". Para probarlo se crearon `muestras.usar_rezago_anual` y `entrenamiento.prob_ocultar_rezago_anual`.
- **Normativa para las preguntas de negocio:** verificada en fuentes oficiales, pero todavía no está en ningún archivo de configuración.
  - **Resolución 315 de 2013 del Ministerio de Transporte** (https://www.alcaldiabogota.gov.co/sisjur/normas/Norma1.jsp?i=51704). Exige segundo conductor si el recorrido supera 8 horas y obliga a la empresa a garantizar los descansos de sus conductores.
  - **Ley 2101 de 2021** (https://funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506). Reduce gradualmente la jornada máxima a 42 h semanales desde julio de 2026. La prensa da el 15 o el 16 de julio; hay que verificarlo en el texto oficial y en el Decreto 1561 de 2022.
  - **Código Sustantivo del Trabajo, jornada máxima:** pendiente de citar el artículo exacto desde la fuente oficial.
  - **Oficios del Ministerio de Transporte de 2024 y 2025** (https://mintransporte.gov.co/info/mintransporte/media/anexos/hVsnRpHD.pdf y https://mintransporte.gov.co/info/mintransporte/media/anexos/WOrLn9pt.pdf). Dicen que los conductores se rigen por la jornada del CST. No tienen fuerza de ley.
  - **Advertencia:** algunas guías comerciales atribuyen a la Resolución 315 "5 h de conducción continua y 30 min de descanso". Ese texto **no aparece** en la norma.

### Módulo 2: Conducción distractiva

- **Datos:**
  - **Fuente:** Mendeley Data, DOI 10.17632/mzb4b6dff3.1. Es un zip de 2,56 GB con SHA-256 verificado, descargado a `data/raw/` (no versionado).
  - **Imágenes:** 7.276 válidas más 10 archivos rellenos de ceros, que se excluyeron. Por clase: segura 1679, giro 1339, escribir 1561, hablar 1513, otros 1184.
- **Artículo** (Data in Brief, DOI 10.1016/j.dib.2025.111529, PMC12019831). El texto completo se obtuvo como XML de Europe PMC (licencia CC BY 4.0), guardado en `data/processed/fuentes/`. Dice:
  - 178 conductores de 20 a 50 años, fotografiados con un iPhone 11 y un Moto Edge 50 Fusion durante 30 días en Savar/Ashulia.
  - El aumento de datos se aplicó "online" durante el entrenamiento.
- **Inconsistencias del artículo:**
  - Dice que las imágenes son de 400×600, pero el 91 % son de 640×480 y hay 32 resoluciones distintas.
  - Cita Savar y Ashulia como lugar.
  - Da Zenodo como repositorio (10.5281/zenodo.14908802), mientras el enunciado usa Mendeley.
  - Hay 200 PNG que el artículo no menciona.
- **Hallazgo central:** el dataset son **fotogramas casi consecutivos de sesiones**. Con una partición aleatoria por imagen, **el 84 % de las imágenes de validación y prueba tendría un casi-duplicado en entrenamiento** según pHash.
- **Partición sin fuga:**
  - Los grupos se forman con hash exacto, pHash ≤ 4 (incluido el espejo), coseno de embeddings ResNet-18 ≥ 0,95 y fecha EXIF a ≤ 2 s.
  - Los grupos que superan el 15 % del dataset van completos a entrenamiento. Hay un grupo encadenado de 3.015 imágenes.
  - **Tamaños:** entrenamiento 5018, validación 1137, prueba 1121.
  - **Verificación: 0 pares cruzados entre particiones.** Queda similitud residual justo bajo el umbral, por ejemplo el mismo conductor en otra sesión. Es una limitación: el dataset no trae identificador de conductor.
- **Atajo por metadatos** (regresión logística sobre resolución, formato, brillo, etc.): F1 de 0,24 frente a 0,20 del azar. Es débil.
- **Modelos:**
  - Redes livianas por el caso de uso, cómputo embebido en el vehículo.
  - Sin volteo horizontal por defecto, porque puede alterar la semántica del giro o de la mano del teléfono.
  - Parada temprana por F1 macro de validación.

## 5. Estado por módulo

### Módulo 1

| Componente | Estado |
|---|---|
| Datos, series, anomalías, cobertura mensual, partición (`src/preparar_datos.py`) | ✅ Completo |
| Calendario con 22 pruebas en verde (`python -m pytest modulo1_demanda/tests`) y análisis descriptivo con hipótesis (`src/eda.py`) | ✅ Completo |
| 5 modelos, métricas, `entrenar.py`, `demo.py` (~20 s) | ✅ Completo |
| Búsqueda: `lineal` (7 configuraciones, MASE val 1,2297), `ets` (18, 1,2268) y `mlp` (30, mejor la 20 con **1,0434**, 314 s) | ✅ Completo (`resultados/busqueda_*.csv`, `configs/mejor_*.yaml`) |
| Búsqueda `rnn` | ⚠️ **Inconsistente.** `busqueda_rnn.csv`, `mejor_rnn.yaml`, `m1_busqueda_rnn.png` y `presupuesto_busqueda.json` vienen de una prueba antigua con 2 configuraciones. La búsqueda real de 30 se interrumpió en la 17/30 (`resultados/log_experimento_parte2.txt`; la 13 terminó con MASE val 0,9856). **Las RNN son muy lentas** con orígenes diarios y 7 workers en paralelo |
| 30 semillas (`semillas_mlp.csv`, `semillas_rnn.csv`) | ⚠️ **Parcial:** solo 3 semillas de prueba. Los modelos `*_final.pt` no son los definitivos |
| Ablación Poisson vs MSE (`ablacion_perdida.csv`) | ⚠️ Parcial: 3 semillas por variante; la config pide 10 |
| Experimento del rezago anual (`experimento_rezago.csv`, 3 variantes × 5 semillas) | ✅ Corrido, pero **sin analizar**: falta concluir si se confirma la hipótesis |
| `resultados/comparacion_modelos.md` | ❌ No existe |
| Figuras comunes (`m1_busqueda_*`, `m1_curvas_aprendizaje_*`, `m1_arquitectura_*`, `m1_semillas_boxplot`, `m1_pronostico_vs_real`, `m1_error_horizonte`) | ⚠️ Existen, pero se generaron con resultados parciales. Hay que regenerarlas |
| Preguntas de negocio, archivo de parámetros operativos, modelo de producción y pronóstico de abril de 2026 para la app | ❌ No iniciado (fase C) |

Logs: `log_experimento.txt` y `log_experimento_parte1.txt` son idénticos; `log_experimento_parte2.txt` contiene solo la RNN interrumpida.

**Métricas preliminares de la fase B1.** Son de una sola semilla, con orígenes cada 7 días y **antes** de enmascarar anomalías, así que **no son finales**:

| Modelo | MASE prueba | Cobertura P90 | MASE fuera de tiempo | Cobertura P90 |
|---|---|---|---|---|
| Ingenuo estacional | 1,36 | 0,89 | 1,43 | 0,88 |
| Ridge | 1,20 | 0,95 | 1,62 | 0,72 |
| ETS | 1,15 | 0,89 | 1,25 | 0,87 |
| MLP | 1,03 | 0,87 | 1,77 | 0,51 |
| GRU | 1,22 | 0,95 | 1,18 | 0,70 |

### Módulo 2

| Componente | Estado |
|---|---|
| Descarga, artículo, inventario, procesamiento a 320 px (190 MB), duplicados, partición, verificación de fuga, resumen descriptivo (`src/preparar_datos.py --sin-descarga`, ~3–5 min) | ✅ Completo |
| Atajo por metadatos, logística, `cnn_cero`, `transfer` (una corrida cada uno), `benchmark.py`, `demo.py` | ✅ Corrido, ⚠️ con dudas (ver abajo) |
| Diagnóstico de por qué el transfer rinde poco (`src/diagnostico.py --paso {lote,pesos,logistica}`) | ⚠️ **Interrumpido.** Solo existe `figures/m2_diag_lote.png`, que nadie ha revisado. Los pasos `pesos` y `logistica` no dejaron salida |
| Benchmark con la CPU libre | ❌ Pendiente. El actual se midió con la CPU compartida y sus tiempos están inflados |
| Búsqueda, 30 semillas, evaluación final, Grad-CAM, política de alertas, preguntas de negocio | ❌ No iniciado |

**Métricas de una corrida** (F1 macro en prueba): azar 0,20; metadatos 0,24; logística sobre MobileNetV3-Large congelada a 160 px 0,48; **`cnn_cero` 0,65** (128 px, 394 k parámetros); `transfer` MobileNetV3-Large 0,52 (160 px, 2 bloques, 957 k entrenables, mejor época 2).
- **Problema abierto:** el transfer y la logística rinden menos que la CNN desde cero, lo que no es lo esperado.
  - La exactitud de entrenamiento es alta (0,89–0,92) y la de validación ronda 0,5–0,6: sobreajuste o cambio de dominio entre sesiones.
  - **La logística eligió C = 0,001, el extremo de la rejilla:** hay que ampliarla.
  - Hay que confirmar que los pesos de ImageNet se cargan, que la normalización es la de `weights.transforms()` y que las características se extraen en modo `eval` después del pooling.
  - Si resulta ser un error de código generado por IA, es un candidato para la Cacería de la alucinación.

**Costos (CPU compartida, valores inflados):** MobileNetV3-Small a 160 px ≈ 4 min por corrida de 15 épocas; MobileNetV3-Large a 160 px ≈ 15 min; las redes a 224 px y EfficientNet no son prácticas en esta CPU.

### Módulo 3, aplicación, reporte y videos

- **Módulo 3:** ❌ no iniciado. El dataset es el de Kaggle de Aman Mehra. La versión previa del otro equipo anotó que hay ~1,6 interacciones por usuario, lo que anticipa un problema de arranque en frío.
- **Aplicación web:** ❌ no iniciada. Se planea en **Streamlit** (ya está en `requirements.txt`).
- **Reporte (blog):** ❌ no iniciado. Hay plantillas en `reporte/caceria_alucinacion.md` y `reporte/uso_ia.md`, ambas **vacías**: hay que llenarlas.
- **Videos:** ❌ pendientes.

## 6. Próximos pasos (en orden)

### Módulo 1

1. **Terminar la búsqueda de la RNN** sin repetir la de lineal, ETS y MLP.
   - Fijar `busqueda.n_workers × busqueda.hilos_por_worker` ≤ 8 hilos en total, o menos si hay otro proceso entrenando.
   - En cada época, validar con un subconjunto fijo de orígenes (por ejemplo, cada 2 días) y dejar la evaluación final con todos.
   - Considerar bajar las épocas máximas.
   - Comando de referencia: `python modulo1_demanda/src/buscar.py --modelo rnn` (revisa `--help`).
2. **Analizar `experimento_rezago.csv`** y decidir `usar_rezago_anual` y `prob_ocultar_rezago_anual`. Si eso cambia la configuración del MLP, repetir su búsqueda.
3. **30 semillas** de las mejores configuraciones del MLP y la RNN, y la ablación de pérdida con 10 semillas (`src/semillas.py`, `src/ablaciones.py`).
4. Generar `comparacion_modelos.md` y **regenerar todas las figuras**, con `src/experimento.py` como comando único.
5. **Fase C, preguntas de negocio:**
   - **Archivo `configs/operacion.yaml`:** capacidad por clase de vehículo, ocupación objetivo, tiempo de ciclo por ruta, horas de operación, jornada y descansos, ausentismo y costos. Cada valor con su fuente o marcado como supuesto. Las capacidades se pueden contrastar con la ocupación observada en `m1_diario_detalle.csv`.
   - **Fórmula de despachos y vehículos por ruta y día.** Debe incluir el sentido de regreso: la flota de un par se dimensiona con los despachos de ambos sentidos y las vueltas por vehículo.
   - **Conductores**, con la normativa de la sección 4.
   - **Pronóstico puntual vs. P90 en la prueba:** pasajeros sin atender y vehículos-día sobrantes con la mejor red y con la mejor línea base, y cómo cambia la decisión según el costo relativo de quedarse corto frente a sobrar.
   - **Temporada alta:** fin de año de 2023 frente a una semana normal, y la recomendación entre flota propia, arrendada o convenios.
   - **Sensibilidad** a ±10 % de la demanda y al parámetro más influyente.
   - **Limitaciones:** solo se registra el abordaje en la terminal de origen, el sentido de regreso es otra serie y la demanda está censurada por la oferta.
   - **Modelo de producción** entrenado con todos los datos completos, y archivo con el pronóstico de abril de 2026 (puntual y P90 por ruta y día) para la app.
6. **Fundamentación matemática** para el reporte: ecuaciones de la LSTM/GRU, derivación de la NLL de Poisson y de la pérdida cuantílica (Laplace asimétrica), definiciones de MASE, cobertura y pinball, y el modelo de flota y conductores.

### Módulo 2

1. **Terminar el diagnóstico**, punto por punto:
   - revisar `figures/m2_diag_lote.png`;
   - correr `diagnostico.py --paso pesos` y `--paso logistica`;
   - en la logística, estandarizar, ampliar la rejilla de C y comparar MobileNetV3-Large, ResNet18 y EfficientNet-B0 a 160 y 224 px;
   - probar el transfer con lr de base 1e-4, lr de cabeza 1e-3, coseno y label smoothing;
   - comprobar el determinismo.
2. **Repetir `benchmark.py --condicion cpu_libre`** con la máquina sin otros procesos. Con eso se decide la base y el tamaño de entrada, y si las 30 semillas corren aquí de noche o en Google Colab.
3. **Búsqueda aleatoria con presupuesto registrado** de `cnn_cero` y `transfer`. Luego **30 semillas** de cada uno; la logística es determinista y se corre una vez.
4. **Evaluación en prueba:**
   - exactitud, F1 macro, precisión y sensibilidad por clase, y matriz de confusión;
   - **10 imágenes bien clasificadas y 10 mal clasificadas**, explicadas.
5. **Grad-CAM** (Selvaraju et al., 2017, ICCV), implementado con hooks, sobre aciertos y errores: ¿mira al conductor y al teléfono, o al fondo?
6. **Política de alertas:**
   - Propuesta a justificar: **sin alerta** = conducción segura + giro; **con alerta** = escribir, hablar y otros.
   - Tabla de falsas alarmas y distracciones no detectadas por cada 1.000 imágenes según el umbral, y elección del umbral según el costo relativo de cada error.
   - Hipótesis de generalización a una flota colombiana y medidas preventivas.

### Después

Módulo 3, aplicación en Streamlit (con la demanda, la clasificación con Grad-CAM y el recomendador), reporte en formato blog, videos y llenar la Cacería de la alucinación.

## 7. Candidatos para la «Cacería de la alucinación»

Solo cuentan los errores **de una IA**, con el prompt literal. Un hallazgo inventado se penaliza más que uno faltante. Hay que reconstruir los prompts desde el historial de la conversación con la IA.

1. **Datos del mundo real, normativa.** Guías en línea (y potencialmente una IA) atribuyen a la Resolución 315 de 2013 "5 h de conducción continua / 30 min de descanso", y el texto oficial no lo dice. Solo cuenta si se documenta una IA que lo afirme.
2. **Datos del mundo real, calendario escolar.** El orquestador le pidió al agente aplicar el receso de octubre a "la semana" anterior al festivo, y el agente lo implementó de lunes a domingo. El Decreto 1373 de 2007 dice "cinco (5) días". Se corrigió con la fuente primaria.
3. **Concepto o código.** El rezago anual con bandera de disponibilidad, diseñado con ayuda de IA, introduce una confusión que hace colapsar el MLP fuera de tiempo. Primero hay que confirmarlo con `experimento_rezago.csv`.
4. **Datos del mundo real, dataset del Módulo 2.** El artículo afirma una resolución de 400×600 que no se cumple. Es un error de los autores, no de una IA. Solo sirve si una IA repitió esa cifra.
5. **Código, Módulo 2.** Posible error en el transfer o la logística (ver la sección 5), pendiente de diagnóstico.
6. **Diseño o supuesto de la IA en el análisis descriptivo.** El agente supuso cuál es la "ciudad grande" de cada par (por ejemplo Sogamoso frente a Duitama) sin dato del DANE, y se reformuló H7.
7. **Bibliografía, proyecto de otro equipo.** Escribe "Afradi" en lugar de Afridi. No es de nuestra IA, así que no cuenta, pero sirve como lección.

## 8. Proyecto de otro equipo (`RNA-Trabajo-3-main/`)

Lo pegó el usuario como referencia. Está **ignorado en git y no debe subirse**: es trabajo ajeno, trae nombres de terceros y un modelo de 98 MB. Su informe lista como integrantes a Daniel Felipe Garzón Acosta, Jhanuar Castro López y Juan Felipe Moreno.

**Decisión: no copiarlo ni disfrazarlo como propio.** Se usa solo como referencia, y si se toma alguna idea se cita. En la revisión se encontró:

- **Módulo 1:** usa datos sintéticos, hace parada temprana sobre el conjunto de prueba, y el modelo guardado no coincide con el código.
- **Módulo 2:** usa el mismo dataset con partición aleatoria por imagen, así que su 94,7 % probablemente está inflado por la fuga.
- **Módulo 3:** hay fuga de la etiqueta en las variables de entrada, y el umbral se elige con el conjunto de prueba.
- **App:** FastAPI con usuario y contraseña admin/admin escritos en el cliente, y devuelve números aleatorios como si fueran pronósticos.

## 9. Antes de hacer commit

- **No se suben:** `RNA-Trabajo-3-main/`, `.venv/`, `.claude`, `**/data/raw/*`, `modulo2_conduccion/models/preentrenados/` (pesos de ImageNet, que se descargan solos) y `m2_embeddings.npy`.
- **Archivos pesados regenerables que hoy sí subirían:**
  - `modulo1_demanda/resultados/predicciones_*.csv` (~14 MB cada uno, ~130 MB en total);
  - `modulo2_conduccion/data/processed/m2_pares_similares.csv` (28 MB).

  Conviene ignorarlos o comprimirlos (`.csv.gz`), salvo que la app los necesite. Las imágenes procesadas del Módulo 2 (190 MB, `data/processed/imagenes/`) **sí deben subirse**, porque el enunciado exige los datos procesados en el repositorio.
- Hacer commits separados por tema para que el historial refleje el trabajo real: calendario y análisis descriptivo del M1, modelos del M1, datos del M2, modelos del M2 y este documento.
- Hay un proceso `python -` (Python global, PID 2384, iniciado el 30-nov a las 22:04) que no es de los agentes. Probablemente es de VS Code o de Jupyter.

## 10. Comandos útiles

```bash
# Módulo 1
python modulo1_demanda/src/preparar_datos.py --config modulo1_demanda/configs/datos.yaml --sin-descarga
python modulo1_demanda/src/eda.py --config modulo1_demanda/configs/datos.yaml
python modulo1_demanda/src/demo.py                      # < 2 min
python modulo1_demanda/src/entrenar.py --modelo mlp --set entrenamiento.lr=0.0005
python modulo1_demanda/src/experimento.py               # experimento completo (largo)
python -m pytest modulo1_demanda/tests

# Módulo 2
python modulo2_conduccion/src/preparar_datos.py --sin-descarga
python modulo2_conduccion/src/entrenar.py --modelo cnn_cero
python modulo2_conduccion/src/demo.py
python modulo2_conduccion/src/benchmark.py --condicion cpu_libre
```

Usa siempre el intérprete del entorno (`.venv\Scripts\python.exe` en Windows) y revisa `--help` y los README de cada módulo (`modulo1_demanda/README.md`, `modulo2_conduccion/README.md`).
