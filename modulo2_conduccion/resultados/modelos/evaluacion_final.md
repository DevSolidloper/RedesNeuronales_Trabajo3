# Módulo 2 — Evaluación final en prueba (cnn_cero)

Exactitud **0.657**, F1 macro **0.653** sobre 1121 imágenes.

| clase | precisión | sensibilidad | F1 | n |
|---|---|---|---|---|
| conduccion_segura | 0.584 | 0.718 | 0.644 | 266 |
| giro | 0.517 | 0.787 | 0.625 | 207 |
| escribir_telefono | 0.942 | 0.704 | 0.806 | 230 |
| hablar_telefono | 0.962 | 0.647 | 0.773 | 232 |
| otros | 0.464 | 0.376 | 0.415 | 186 |

## Política de alertas

Con alerta: escribir_telefono, hablar_telefono, otros. P(alerta) es la suma de sus probabilidades. Prevalencia de imágenes con alerta en prueba: 57.8 %. Umbral elegido en validación con costo 5:1 (no detectada : falsa alarma): **0.2**.

| umbral | falsas alarmas por 1.000 | distracciones no detectadas por 1.000 | sensibilidad | precisión | costo por 1.000 |
|---|---|---|---|---|---|
| 0.05 | 299 | 3 | 0.995 | 0.658 | 312 |
| 0.1 | 266 | 18 | 0.969 | 0.678 | 355 |
| 0.2 | 174 | 77 | 0.867 | 0.742 | 558 |
| 0.3 | 103 | 144 | 0.752 | 0.809 | 821 |
| 0.4 | 62 | 172 | 0.702 | 0.867 | 923 |
| 0.5 | 45 | 187 | 0.676 | 0.898 | 981 |
| 0.6 | 24 | 211 | 0.636 | 0.938 | 1077 |
| 0.7 | 10 | 224 | 0.613 | 0.973 | 1129 |
| 0.8 | 4 | 241 | 0.583 | 0.990 | 1208 |
| 0.9 | 0 | 279 | 0.517 | 1.000 | 1396 |
| 0.95 | 0 | 320 | 0.446 | 1.000 | 1601 |

Ejemplos mostrados (id, real, predicha, confianza):

- bien clasificadas: conduccion_segura_01585 (segura→segura, 0.78); conduccion_segura_00972 (segura→segura, 0.90); giro_01093 (giro→giro, 0.78); giro_00687 (giro→giro, 0.63); escribir_telefono_00476 (escribir→escribir, 0.97); escribir_telefono_01318 (escribir→escribir, 1.00); hablar_telefono_00447 (hablar→hablar, 1.00); hablar_telefono_00439 (hablar→hablar, 0.50); otros_00077 (otros→otros, 0.99); otros_01034 (otros→otros, 0.71)
- mal clasificadas: conduccion_segura_00953 (segura→otros, 0.88); conduccion_segura_00073 (segura→giro, 0.87); giro_00657 (giro→otros, 0.85); giro_00565 (giro→otros, 0.83); escribir_telefono_01198 (escribir→segura, 0.98); escribir_telefono_00990 (escribir→segura, 0.96); hablar_telefono_00442 (hablar→segura, 0.95); hablar_telefono_01050 (hablar→segura, 0.94); otros_00234 (otros→hablar, 0.99); otros_00081 (otros→hablar, 0.96)