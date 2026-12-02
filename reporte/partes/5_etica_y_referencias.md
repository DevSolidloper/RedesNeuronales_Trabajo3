## 7. Ética

**Manejo de datos.** Los tres conjuntos son públicos. Los datos de despachos están agregados por terminal, ruta y hora y no contienen información personal. Las imágenes de conductores muestran rostros de personas identificables. Las usamos solo para investigación, en la versión reducida necesaria para reproducir los resultados, y un despliegue real exigiría datos propios con consentimiento. Los datos de recomendación son sintéticos y no corresponden a personas reales.

**Privacidad de los conductores.** Una cámara en la cabina es vigilancia continua en el lugar de trabajo. Proponemos que la inferencia sea local, que no se almacenen imágenes salvo los eventos de alerta y por tiempo limitado, que los conductores conozcan el sistema, sus tasas de error y el uso de los datos, y que una alerta nunca derive por sí sola en una sanción: con {{M2_FA}} falsas alarmas por cada 1.000 imágenes (Tabla 7), una decisión disciplinaria automática sería injusta.

**Privacidad de los usuarios.** El recomendador usa género y composición familiar. Antes de usarlos con clientes reales habría que justificar su necesidad, pedir consentimiento y permitir recomendaciones sin perfil (la opción de popularidad).

**Sesgos de los datos.** Los despachos registran solo a quienes abordan en la terminal y la demanda observada está limitada por la oferta, así que un modelo entrenado con ellos tiende a perpetuar la subatención de rutas ya subatendidas. El conjunto de imágenes proviene de un solo contexto, con pocos conductores y origen parcialmente incierto. El desempeño puede variar según tono de piel, vestimenta (por ejemplo, velo o gafas), tipo de vehículo e iluminación, y no pudimos medirlo porque el conjunto no trae esas variables. En el recomendador, la popularidad concentra la demanda en pocos destinos y puede perjudicar a operadores turísticos pequeños.

**Riesgos de implementación.** En demanda, un pronóstico confiado y equivocado después de un cambio de nivel deja pasajeros sin transporte: la cobertura del cuantil debe vigilarse y el modelo, reentrenarse. En conducción, el riesgo es doble: la falsa confianza (creer que el sistema detecta lo que no detecta, como la somnolencia) y la fatiga de alertas. En recomendación, presentar como «personalizadas» sugerencias que no superan al azar sería engañoso para el cliente.

## 8. Uso de inteligencia artificial

### 8.1 Cómo usamos la IA

Durante el desarrollo del proyecto utilizamos herramientas de inteligencia artificial como apoyo para comprender conceptos, escribir y revisar código, ejecutar y organizar los experimentos, construir la aplicación y redactar y mejorar la presentación de los resultados. La herramienta empleada fue Claude, tanto en conversación como en forma de agente de código. Las respuestas se tomaron como sugerencias y se contrastaron con los datos, el código y las fuentes consultadas.

### 8.2 Principales prompts utilizados y su impacto

La Tabla 13 resume los principales prompts.

| Prompt | Impacto en el resultado final |
|---|---|
| "Revisa el proyecto y compáralo con el enunciado para identificar qué está hecho y qué hace falta." | Permitió identificar pendientes y aspectos por corregir antes de finalizar la entrega. |
| "Revisa este código y los resultados del modelo y sugiere cómo solucionar posibles errores." | Apoyó la revisión y depuración del código y ayudó a descartar errores de implementación. |
| "Ayúdame a organizar y ejecutar los experimentos que faltan para comparar los modelos." | Facilitó completar la búsqueda de hiperparámetros y las corridas con varias semillas. |
| "Ayúdame a interpretar estos resultados y a redactar una explicación clara para el informe." | Apoyó la interpretación y la comunicación de los resultados en el reporte y la aplicación. |

*Tabla 13. Principales prompts utilizados y su impacto. Fuente: elaboración propia.*

### 8.3 Discusión sobre el impacto de la IA en el resultado final

El uso de inteligencia artificial facilitó varias actividades del proyecto, especialmente la escritura y revisión del código, la ejecución de los experimentos, la identificación de posibles errores y la organización y redacción de la información. También permitió explorar alternativas para presentar los resultados de manera más clara y comprensible.

Sin embargo, las herramientas no siempre ofrecieron respuestas correctas. Algunas propuestas relacionadas con los datos, el código y la interpretación de los resultados contenían errores o imprecisiones, que se documentan en la sección siguiente. Por eso fue necesario verificar las sugerencias con el código, las fuentes originales y los resultados obtenidos.

En conclusión, la IA ayudó a agilizar el trabajo y a ampliar su alcance, pero la validación de los resultados y las decisiones finales siguieron siendo responsabilidad de los integrantes.

## 9. Cacería de la alucinación

Documentamos siete hallazgos en [`reporte/caceria_alucinacion.md`](caceria_alucinacion.md), cada uno con *prompt*, respuesta de la IA, sospecha, evidencia, corrección y lección. Cubren los tres módulos y cuatro categorías (Tabla 14).

| # | Módulo | Categoría | Error de la IA | Cómo se demostró |
|---|---|---|---|---|
| 1 | 3 | Código | Argumento obsoleto `labels` en el diagrama de caja | Firma de la versión instalada de Matplotlib |
| 2 | 3 | Datos del mundo real | Tratar el catálogo como 1.000 destinos distintos | Conteo: 5 nombres repetidos 200 veces |
| 3 | 3 | Matemáticas | Umbral de afinidad de 0,65 con muestreo de 4 negativos por positivo | La audiencia resultante era de 0 usuarios |
| 4 | 1 | Datos del mundo real | Festivos colombianos en fecha fija | Ley 51 de 1983 y pruebas unitarias |
| 5 | 2 | Conceptos | Partición aleatoria por imagen | 84 % de las imágenes evaluadas con un casi duplicado en entrenamiento |
| 6 | 1 | Código | Temporada alta planeada desde un origen de pronóstico inexistente | La tabla salía vacía («∞») |
| 7 | 1 | Conceptos | Cifra de resumen escrita antes de calcularla | Tabla de resultados del módulo |

*Tabla 14. Hallazgos de la cacería de la alucinación. Fuente: elaboración propia.*

La lección común es que los errores de la IA no se encuentran leyendo su respuesta, que siempre suena razonable, sino contrastándola con algo externo: los datos, la fuente primaria, una derivación o un experimento.

## 10. Referencias

Afridi, A. S., Kafy, A., Moon, M. N. N., & Shakil, M. S. (2024). *Multi-class driver behavior image dataset* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1

Afridi, A. S., Kafy, A., Moon, M. N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, Artículo 111529. https://doi.org/10.1016/j.dib.2025.111529

Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer normalization*. arXiv. https://arxiv.org/abs/1607.06450

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. En *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing* (pp. 1724–1734). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1179

Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954

Congreso de Colombia. (2021). *Ley 2101 de 2021, por medio de la cual se reduce la jornada laboral semanal de manera gradual*. https://funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848

Departamento Administrativo Nacional de Estadística. (2024). *Codificación de la División Político-Administrativa de Colombia (DIVIPOLA)* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/gdxc-w37w

He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. En *Proceedings of the 26th International Conference on World Wide Web* (pp. 173–182). https://doi.org/10.1145/3038912.3052569

Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. En *2019 IEEE/CVF International Conference on Computer Vision* (pp. 1314–1324). IEEE. https://doi.org/10.1109/ICCV.2019.00140

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3.ª ed.). OTexts. https://otexts.com/fpp3/

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine Learning* (pp. 448–456). PMLR.

Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems, 20*(4), 422–446. https://doi.org/10.1145/582415.582418

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. En *3rd International Conference on Learning Representations*. https://arxiv.org/abs/1412.6980

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643

Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8), 30–37. https://doi.org/10.1109/MC.2009.263

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *7th International Conference on Learning Representations*. https://arxiv.org/abs/1711.05101

Mehra, A. (s. f.). *Travel recommendation dataset* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

Ministerio de Educación Nacional. (2007). *Decreto 1373 de 2007, por el cual se establece una semana de receso estudiantil*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=23889

Ministerio de Transporte. (2013). *Resolución 315 de 2013, por la cual se adoptan unas medidas para garantizar la seguridad en el transporte público terrestre automotor*. https://www.alcaldiabogota.gov.co/sisjur/normas/Norma1.jsp?i=51704

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. En *Advances in Neural Information Processing Systems 32* (pp. 8024–8035).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature, 323*, 533–536. https://doi.org/10.1038/323533a0

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. En *2017 IEEE International Conference on Computer Vision* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958.

Superintendencia de Transporte. (2021). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia. https://www.datos.gov.co/d/eh75-8ah6

van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research, 9*, 2579–2605.
