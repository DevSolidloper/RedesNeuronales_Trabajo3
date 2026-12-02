# Módulo 3 — Recomendación de destinos de viaje

Datos: *Travel Recommendation Dataset* de Aman Mehra (Kaggle,
https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset). Los cuatro CSV originales van en `data/raw/`
(no versionados); los procesados que usan los modelos están en `data/processed/`.

## Comandos

```bash
python -m modulo3_recomendacion.src.experimento      # todo: datos -> referencias -> búsqueda -> 30 semillas -> evaluación
python -m modulo3_recomendacion.src.demo             # demostración (< 10 s)
python -m modulo3_recomendacion.src.evaluar          # métricas, preguntas de negocio y figuras con los modelos guardados
python -m pytest modulo3_recomendacion/tests
```

Parámetros en `configs/datos.yaml` (partición, K, umbral de relevancia) y `configs/modelos.yaml` (referencias, red, búsqueda,
supuestos de la campaña). Se sobreescriben con `--set`, por ejemplo `--set red_neuronal.dim_embedding=32`.

## Qué hace cada archivo de `src/`

| Archivo | Función |
|---|---|
| `preparar_datos.py` | Une historial y reseñas, particiona por usuario (*leave-one-out*) y codifica las variables de contenido. |
| `modelos.py` | Popularidad, filtrado colaborativo por SVD y red híbrida de dos torres. |
| `entrenar.py` | Entrena las referencias y la red (entropía cruzada binaria con muestreo de negativos, parada temprana). |
| `buscar.py` | Búsqueda aleatoria de hiperparámetros con presupuesto registrado. |
| `semillas.py` | 30 semillas de la configuración final; guarda como modelo final la corrida mediana en validación. |
| `evaluar.py` | Precision, Recall, NDCG, cobertura, concentración, usuarios nuevos, campaña, perfiles de ejemplo y figuras. |

## Advertencias sobre los datos y los resultados

- Los datos son **sintéticos** (correos de plantilla, reseñas repetidas, interacciones casi uniformes).
- El catálogo tiene 1.000 identificadores de destino pero solo **5 nombres distintos**, y hay 3 combinaciones de preferencias.
- Con 324 usuarios de prueba, ningún modelo se distingue del azar (3,2 aciertos esperados en el top 10; los modelos logran
  entre 2 y 5). Las diferencias entre modelos son menores que la variación entre semillas. Ver el reporte técnico.
- Solo el historial trae fecha; las reseñas se ubican antes por convención, de modo que el orden temporal es en parte un supuesto.
