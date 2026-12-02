# Uso de IA

Registro de las herramientas de IA utilizadas, los principales *prompts* y su impacto en el resultado final.

## Herramientas

| Herramienta | Uso |
|---|---|
| Agente de código con un orquestador y dos subagentes (uno de solo lectura y uno que escribe), descrito en `ESTADO_DEL_PROYECTO.md`, sección 2 | Módulos 1 y 2: descarga y preparación de datos, calendario, análisis descriptivo, modelos, partición sin fuga y diagnósticos. Módulo 3 y primera versión de la aplicación. |
| Claude (aplicación de escritorio) con acceso al equipo mediante Desktop Commander | Sesión del 1 de diciembre de 2026: auditoría del repositorio frente al enunciado, experimentos pendientes, preguntas de negocio del Módulo 1, evaluación e interpretabilidad del Módulo 2, aplicación web y redacción del reporte. |

## Principales prompts

Los de las primeras filas son los que quedaron registrados en `caceria_alucinacion.md`; los de la sesión del 1 de diciembre se copian literalmente de la conversación.

| Fecha | Herramienta | Módulo / tarea | Prompt (literal) | Impacto en el resultado |
|---|---|---|---|---|
| 2026-11-28 | Asistente LLM | M1, calendario | «Escribe una función en Python que marque los días festivos en Colombia para construir variables exógenas de demanda de transporte intermunicipal.» | Primera versión del calendario, con festivos en fecha fija. Se corrigió con la Ley 51 de 1983 (ver Cacería, hallazgo 4) y quedó cubierta por pruebas unitarias. |
| 2026-11-29 | Asistente LLM | M2, partición | «Divide el dataset de imágenes de conducción distraída en 70% entrenamiento, 15% validación y 15% prueba usando train_test_split de scikit-learn.» | Partición aleatoria con fuga de información. Se reemplazó por la partición por grupos de imágenes casi duplicadas (hallazgo 5). |
| 2026-12-01 | Agente de código | M3, figuras y perfiles | «Genera la función generar_todas_figuras para evaluar.py del Módulo 3 incluyendo un boxplot comparativo de las 30 semillas de la red neuronal frente a Popularidad y SVD.» | Figuras del Módulo 3; requirió corregir un argumento obsoleto y la deduplicación de destinos (hallazgos 1 y 2). |
| 2026-12-01 | Agente de código | M3, campaña | «Define los parámetros de simulación de campaña promocional mensual en modelos.yaml y calcula la audiencia objetivo y conversiones esperadas.» | Supuestos de la campaña; el umbral de afinidad propuesto dejaba la audiencia en cero y se recalibró (hallazgo 3). |
| 2026-12-01 | Claude | Auditoría | «ese es el enunciado, quiero que lo de uso de ia y demas coasa por ahora las ignores, lee que llevamos de lo que se pide, que falta etc» | Lista de lo hecho y lo faltante por entregable. Detectó que los resultados del Módulo 3 no se distinguían del azar, que la aplicación mostraba un umbral equivocado y que el resumen del reporte afirmaba cosas que el repositorio no hacía (hallazgos 7 y 9). |
| 2026-12-01 | Claude | Plan y entorno | «vamos en orden, que deberiamos hacer primero? el objetivo general de esta sesion es dejar todo ya listo y hecho» | Entorno reproducido en una máquina distinta (pruebas y demostraciones en un clon limpio) y cierre del diagnóstico del Módulo 2: no era un error de código. |
| 2026-12-01 | Claude | Priorización | «es hoy» (respuesta a «¿Cuándo es la entrega?») | Cambio de plan hacia cobertura: 30 semillas y búsqueda de la red recurrente del Módulo 1, preguntas de negocio (`operacion.yaml`, `negocio.py`), evaluación, alertas y Grad-CAM del Módulo 2, pestañas de la aplicación y redacción del reporte. |
| 2026-12-01 | Claude | Continuación | «continua» | Resultados finales del Módulo 1, ensamblado del reporte con figuras y tablas numeradas y verificación de que toda referencia está citada. |
| 2026-12-01 | Claude | Módulo 2 completo | «no hay manera de terminar todo hasta antes de las 12? pero sin decir que falto algo o que no hicimos x cosa por falta de tiempo» | La IA no aceptó escribir que algo estaba hecho sin estarlo y propuso reorganizar los experimentos para que cupieran: búsqueda aleatoria con presupuesto pequeño y explícito, base preentrenada más liviana con activaciones en caché y 30 semillas de cada red. |

## Discusión del impacto

**Qué hizo la IA.** Casi todo el código, las figuras y el primer borrador del reporte fueron escritos por herramientas de IA siguiendo instrucciones del equipo. El aporte fue sobre todo de velocidad y de cobertura: sin ella no habríamos tenido verificación de fuga con cuatro criterios, evaluación con origen rodante, 30 semillas en los tres módulos ni una aplicación con los tres módulos.

**Qué decidió el equipo.** La partición temporal del Módulo 1 (y dejar 2024 por fuera), las rutas, la regla de que ningún parámetro vaya en el código, la exigencia de citar normas desde su fuente primaria y la decisión de no reutilizar el trabajo de otro equipo. También las prioridades de la última sesión.

**Dónde falló la IA.** Los errores documentados en la Cacería de la alucinación tienen un patrón: la IA propone lo habitual (festivos en fecha fija, partición aleatoria, un umbral de 0,65) sin mirar los datos concretos, y redacta conclusiones más optimistas de lo que sostienen las cifras («supera consistentemente»). Los detectamos contrastando contra los archivos, las fuentes primarias y el azar, no leyendo el código.

**Qué cambió en el resultado final.** Dos conclusiones del trabajo son distintas de las que la IA escribió primero: que el recomendador no supera al azar y que la red convolucional varía mucho entre semillas. En ambos casos la corrección vino de repetir el experimento con 30 semillas y de traducir las métricas a conteos.

**Riesgo.** La IA produce más de lo que el equipo alcanza a revisar con el mismo cuidado. Los supuestos operativos del Módulo 1 (sillas por clase de vehículo, tiempos de viaje, costos) los propuso la IA y están marcados como supuestos en `configs/operacion.yaml`; antes de usarlos en una decisión real deben reemplazarse por datos de la empresa.
