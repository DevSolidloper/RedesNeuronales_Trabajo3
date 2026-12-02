# Sistema inteligente para una empresa de transporte: pronóstico de demanda, conducción distractiva y recomendación de destinos

**Trabajo 3 — Redes neuronales y algoritmos bioinspirados (2026-02)**
Universidad Nacional de Colombia, Facultad de Minas, Departamento de Ciencias de la Computación y de la Decisión

**Equipo:** Tomás Gómez Cardona, Sebastián Ocampo Galvis, Juan Felipe Miranda Arciniegas, Ana Sofía Gómez Zapata y Juan José Baena García.

**Enlaces:** [repositorio](https://github.com/sebocg10/RedesNeuronales_Trabajo3) · aplicación web: _[pendiente de publicar]_ · video promocional: _[pendiente]_

---

## 1. Resumen

Una empresa de transporte intermunicipal necesita tres cosas: saber cuántos pasajeros tendrá en cada ruta durante los próximos 30 días y con qué flota atenderlos, detectar conductores distraídos y sugerir destinos a sus clientes. Construimos un módulo para cada problema y los integramos en una aplicación web. En cada uno comparamos redes neuronales con modelos de referencia sobre los mismos datos y particiones. Los resultados principales son:

- **Demanda (Módulo 1).** Las redes sí aportan: el perceptrón multicapa reduce el MASE de prueba de 1,17 (el mejor modelo de referencia) a alrededor de 0,96, con poca variación entre 30 semillas. Dimensionar la flota con la red en lugar del modelo estadístico baja la demanda sin atender de 4,1 % a 1,2 %, y la red recurrente anticipa el pico de fin de año.
- **Conducción distractiva (Módulo 2).** El resultado es modesto y lo reportamos así: evaluadas con conductores y sesiones que no vieron, las redes alcanzan un F1 macro de {{M2_MEJOR_MEDIA}} en promedio de 30 semillas ({{M2_MEJOR_RED}}), frente a {{M2_LOG_F1}} de la referencia. Una partición aleatoria por imagen habría dado cifras muy superiores, pero infladas por fuga de información: el 84 % de las imágenes de validación y prueba tendría un casi duplicado en entrenamiento.
- **Recomendación (Módulo 3).** Ningún modelo supera de forma demostrable al azar. Los datos son sintéticos y las interacciones no tienen estructura aprovechable; la red neuronal solo aporta mayor cobertura del catálogo. Lo documentamos como un resultado negativo.

La lección transversal es que la forma de evaluar pesa más que la arquitectura: dos de los tres módulos habrían mostrado resultados excelentes y falsos con una partición descuidada.

## 2. Fundamentación matemática común

### 2.1 Neurona artificial y funciones de activación

Una neurona calcula una combinación afín de sus entradas $\mathbf{x}\in\mathbb{R}^n$ y le aplica una función no lineal $\phi$:

$$a = \phi(z), \qquad z = \mathbf{w}^\top \mathbf{x} + b .$$

Una capa densa aplica lo mismo en forma matricial, $\mathbf{a}^{(l)} = \phi(\mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)})$. Las activaciones que usamos se resumen en la Tabla 1:

| Activación | Definición | Dónde se usa |
|---|---|---|
| ReLU | $\phi(z)=\max(0,z)$ | capas ocultas de los tres módulos |
| Sigmoide | $\sigma(z)=1/(1+e^{-z})$ | compuertas de la GRU; salida del recomendador |
| Tangente hiperbólica | $\tanh(z)$ | estado candidato de la GRU |
| Softplus | $\phi(z)=\log(1+e^{z})$ | salidas positivas del pronóstico (media y exceso del cuantil) |
| Softmax | $p_k = e^{z_k}/\sum_j e^{z_j}$ | salida del clasificador de imágenes |

*Tabla 1. Funciones de activación utilizadas. Fuente: elaboración propia.*

### 2.2 Retropropagación

El entrenamiento minimiza una pérdida $L(\theta)$ por descenso de gradiente. La retropropagación (Rumelhart et al., 1986) calcula el gradiente aplicando la regla de la cadena desde la salida hacia la entrada. Con $\boldsymbol{\delta}^{(l)} = \partial L/\partial \mathbf{z}^{(l)}$:

$$\boldsymbol{\delta}^{(L)} = \nabla_{\mathbf{a}^{(L)}}L \odot \phi'(\mathbf{z}^{(L)}), \qquad
\boldsymbol{\delta}^{(l)} = \big(\mathbf{W}^{(l+1)\top}\boldsymbol{\delta}^{(l+1)}\big)\odot \phi'(\mathbf{z}^{(l)}),$$

$$\frac{\partial L}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)}\,\mathbf{a}^{(l-1)\top}, \qquad \frac{\partial L}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)} .$$

En las redes recurrentes el mismo cálculo se despliega a lo largo de los pasos de tiempo, y en las convolucionales los pesos compartidos acumulan el gradiente de todas las posiciones.

### 2.3 Optimizadores

Usamos Adam (Kingma y Ba, 2015) y su variante AdamW (Loshchilov y Hutter, 2019). Con gradiente $g_t$, tasa de aprendizaje $\eta$ y constantes $\beta_1,\beta_2,\epsilon$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,$$

$$\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\qquad \theta_t = \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} .$$

AdamW separa el decaimiento de pesos de la actualización adaptativa: $\theta_t \leftarrow \theta_t - \eta\lambda\theta_{t-1}$.

### 2.4 Regularización

- **Decaimiento de pesos (L2):** penaliza $\tfrac{\lambda}{2}\lVert\theta\rVert^2$ (o, en AdamW, encoge los pesos en cada paso).
- **Dropout (Srivastava et al., 2014):** en entrenamiento cada activación se anula con probabilidad $p$ y el resto se escala por $1/(1-p)$; en inferencia no se aplica.
- **Parada temprana:** se conserva el modelo de la época con mejor métrica de validación y se detiene tras un número fijo de épocas sin mejora.
- **Normalización por lotes (Ioffe y Szegedy, 2015):** $\hat x = (x-\mu_B)/\sqrt{\sigma_B^2+\epsilon}$, $y=\gamma\hat x+\beta$, con media y varianza del lote en entrenamiento y promedios móviles en inferencia. La **normalización por capa** (Ba et al., 2016) hace lo mismo sobre las unidades de cada ejemplo.
- **Aumento de datos** (Módulo 2) y **muestreo de negativos** (Módulo 3), descritos en sus secciones.

Las búsquedas de hiperparámetros son aleatorias (Bergstra y Bengio, 2012): con un presupuesto fijo exploran más valores distintos de cada hiperparámetro que una rejilla, y el presupuesto queda explícito. Los modelos se implementaron en PyTorch (Paszke et al., 2019) y scikit-learn (Pedregosa et al., 2011).

