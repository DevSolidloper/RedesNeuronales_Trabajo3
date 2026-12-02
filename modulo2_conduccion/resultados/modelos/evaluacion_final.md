# Módulo 2 — Evaluación final en prueba (cnn_cero)

Exactitud **0.602**, F1 macro **0.588** sobre 1121 imágenes.

| clase | precisión | sensibilidad | F1 | n |
|---|---|---|---|---|
| conduccion_segura | 0.515 | 0.729 | 0.603 | 266 |
| giro | 0.514 | 0.357 | 0.422 | 207 |
| escribir_telefono | 0.793 | 0.817 | 0.805 | 230 |
| hablar_telefono | 0.870 | 0.634 | 0.733 | 232 |
| otros | 0.371 | 0.387 | 0.379 | 186 |

## Política de alertas

Con alerta: escribir_telefono, hablar_telefono, otros. P(alerta) es la suma de sus probabilidades. Prevalencia de imágenes con alerta en prueba: 57.8 %. Umbral elegido en validación con costo 5:1 (no detectada : falsa alarma): **0.3**.

| umbral | falsas alarmas por 1.000 | distracciones no detectadas por 1.000 | sensibilidad | precisión | costo por 1.000 |
|---|---|---|---|---|---|
| 0.05 | 360 | 0 | 1.000 | 0.616 | 360 |
| 0.1 | 327 | 7 | 0.988 | 0.636 | 363 |
| 0.2 | 292 | 20 | 0.966 | 0.657 | 390 |
| 0.3 | 246 | 55 | 0.904 | 0.680 | 523 |
| 0.4 | 187 | 120 | 0.793 | 0.710 | 785 |
| 0.5 | 134 | 160 | 0.724 | 0.758 | 932 |
| 0.6 | 111 | 183 | 0.684 | 0.781 | 1025 |
| 0.7 | 87 | 196 | 0.660 | 0.815 | 1068 |
| 0.8 | 60 | 209 | 0.639 | 0.861 | 1103 |
| 0.9 | 26 | 230 | 0.602 | 0.931 | 1177 |
| 0.95 | 13 | 275 | 0.525 | 0.958 | 1387 |

Ejemplos mostrados (id, real, predicha, confianza):

- bien clasificadas: conduccion_segura_01573 (segura→segura, 0.95); conduccion_segura_00851 (segura→segura, 0.95); giro_01089 (giro→giro, 0.56); giro_00544 (giro→giro, 0.69); escribir_telefono_00517 (escribir→escribir, 1.00); escribir_telefono_01318 (escribir→escribir, 1.00); hablar_telefono_00446 (hablar→hablar, 1.00); hablar_telefono_00437 (hablar→hablar, 0.99); otros_00077 (otros→otros, 0.88); otros_01034 (otros→otros, 0.75)
- mal clasificadas: conduccion_segura_01038 (segura→escribir, 0.99); conduccion_segura_00415 (segura→escribir, 0.96); giro_00600 (giro→otros, 0.89); giro_00804 (giro→otros, 0.88); escribir_telefono_00271 (escribir→segura, 0.90); escribir_telefono_00402 (escribir→segura, 0.86); hablar_telefono_00206 (hablar→escribir, 0.99); hablar_telefono_00037 (hablar→escribir, 0.96); otros_01081 (otros→segura, 0.93); otros_00398 (otros→escribir, 0.91)