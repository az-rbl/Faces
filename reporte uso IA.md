# Declaración de uso de IA generativa

**Estudiante**
- **Nombre y apellidos**: Raúl Badillo Lora
- **Repositorio (URL)**: https://github.com/az-rbl/Faces
- **Asignatura**: Redes Neuronales Artificiales

## 1. Herramientas utilizadas

| Herramienta | Modalidad | Versión / Modelo | Plan |
|---|---|---|---|
| GitHub Copilot CLI | Interacción conversacional y asistencia de código | GPT-6 Luna (supuesto solicitado para este informe) | Free (supuesto solicitado) |

## 2. Propósito del uso

| Fase del proyecto | Propósito |
|---|---|
| Análisis exploratorio del dataset | Revisar la estructura de CelebA, sus 40 atributos, anotaciones y particiones oficiales. |
| Implementación del forward pass | Proponer la arquitectura CNN para procesar imágenes y obtener predicciones multietiqueta. |
| Implementación del backward pass | Configurar el entrenamiento con Keras; el cálculo de gradientes se delegó a TensorFlow y no se implementó manualmente con `GradientTape`. |
| Diseño del optimizador | Usar Adam con entropía cruzada binaria para los atributos. |
| Experimentos e hiperparámetros | Configurar resolución, tamaño de lote, épocas, validación y callbacks; revisar el uso de memoria y recursos. |
| Redacción del reporte | Preparar documentación de uso y esta declaración de uso de IA. |
| Tests | Comprobar la carga y dimensiones de los datos, la sintaxis y el flujo de entrenamiento en pruebas pequeñas; verificar el modelo binario sin entrenarlo. |
| Otro: clasificador de identidad | Proponer transferencia de aprendizaje desde el modelo CelebA, augmentación en línea para las fotos positivas y muestreo de negativos de CelebA. |

## 3. Prompts o instrucciones proporcionadas

1. «Entrena una red neuronal convolucional en TensorFlow para predecir los atributos de la base de datos CelebA que se encuentra en la carpeta Data».
2. «El manejo del dataset no me parece eficiente; revisa si se está guardando todo en memoria y corrígelo».
3. You are way too rough and keep crashing my computer, already trained the network, now lets go for part two, we must create a different model that detects a single face, it gets a 0 if the face doesn't belong to that one person and 1 if it does. We will load the model that is already trained, drop the classyfing final layer, freeze most of the entry layers, and add a binary crossentropy final layer to tell if it is the face we are looking for. the images of the face we are looking for are in @Face/ however, they are very few, so you must use a data generator to alter them in different ways to make more exemplars, for instance rotations, mirroring and so on. use images of the @Data/img_align_celeba/ folder for our negative examples
4. «No lo entrenes tú, solo dame el código, lo entrenaré yo».


## 4. Uso del contenido generado

| Tarea | Herramienta | Output de la IA | Mi intervención |
|---|---|---|---|
| Entrenamiento de atributos CelebA | GitHub Copilot CLI | Propuesta de CNN multietiqueta, carga por lotes con `tf.data`, evaluación y documentación. | Revisé el código y realicé correcciones propias para que funcionara; también señalé el riesgo de consumo de memoria y pedí mejorar ese manejo. Las correcciones concretas no están registradas en esta conversación. |
| Clasificador binario de identidad | GitHub Copilot CLI | Código para reutilizar el extractor CelebA, añadir una salida binaria, congelar capas, augmentar positivos en línea y muestrear negativos de CelebA. | Delimité el trabajo para recibir solo el código y ejecutar yo el entrenamiento. Revisé y corregí la propuesta según mis necesidades; los cambios específicos no quedaron descritos en el historial. |

## 5. Revisión y edición

- **Revisé el código generado y realicé correcciones propias antes de usarlo.** 

## 6. Limitaciones y consideraciones éticas

El clasificador de identidad usa solo cuatro imágenes positivas, por lo que su validación es débil y las imágenes aumentadas no equivalen a nuevas personas o capturas independientes.
Las imágenes faciales son datos sensibles; se deben usar con autorización, limitar su difusión y proteger los modelos y resultados.
El sistema puede equivocarse por cambios de iluminación, pose o calidad y no debe tratarse como identificación fiable para decisiones importantes.
El modelo clasifica una cara ya recortada; por sí solo no detecta ni localiza rostros en una escena.

## 7. Costo de IA

### Métricas de la conversación

Estimación aproximada del texto conversacional visible relacionado con el proyecto. Se excluyeron herramientas, código transmitido como entrada/salida de herramientas e instrucciones no visibles de sistema. El cálculo de contexto acumulado supone que el historial conversacional se vuelve a procesar en turnos posteriores.

| Métrica | Símbolo | Estimación |
|---|---:|---:|
| Tokens del usuario | T_usuario | ≈ 900 |
| Tokens de la IA | T_IA | ≈ 1.300 |
| Tamaño textual total | T_text | ≈ 2.200 |
| Carga computacional estimada | T_compute | ≈ 15.300 |
| Factor de reprocesamiento | R | ≈ 6,95 |
| Costo monetario estimado | C_estimado | ≈ **0,05 USD** (rango aproximado: 0,02–0,08 USD) |

### Parámetros de costo asumidos

| Parámetro | Símbolo | Valor asumido |
|---|---:|---:|
| Precio por token de input | P_input | 0,000002 USD/token (2,00 USD por millón) |
| Precio por token de output | P_output | 0,000008 USD/token (8,00 USD por millón) |
| Tokens de input acumulados estimados | T_input | ≈ 14.000 |
| Tokens de output estimados | T_output | ≈ 1.300 |

**Supuestos del cálculo:** GPT-6 Luna se usa como modelo supuesto para este ejercicio; las tarifas por millón de tokens son valores hipotéticos de referencia, no una tarifa oficial ni el pago real de la cuenta. Con esos valores, el costo calculado es `14.000 × 0,000002 + 1.300 × 0,000008 = 0,0504 USD`, que se redondea a **0,05 USD**; por la incertidumbre de contar tokens y reconstruir el contexto, se reporta aproximadamente como **0,05 USD (0,02–0,08 USD)**.

La conversación fue analizada mediante estas estimaciones:
- **Tamaño textual total:** T_text ≈ 2.200 tokens.
- **Carga computacional conversacional estimada:** T_compute ≈ 15.300 tokens.
- **Factor de reprocesamiento:** R ≈ 6,95.
- **Costo total estimado de la sesión:** ≈ 0,05 USD (rango aproximado: 0,02–0,08 USD).

**Interpretación :** La estimación representa un coste hipotético de procesamiento, no lo que pagué. Considero que el coste es bajo frente a la ayuda para estructurar el trabajo, aunque fue necesario revisar y corregir el código generado.

**Comentario del estudiante  (2–3 líneas):** La asistencia me resultó útil para acelerar el análisis y preparar el código, pero no sustituye mis pruebas ni mis correcciones. Para próximas sesiones daría antes límites claros de memoria y pediría verificar el flujo con datos pequeños antes de cualquier entrenamiento largo.

## 8. Reflexión general

La IA me ayudó a explorar la estructura de CelebA y a organizar el entrenamiento multietiqueta.
También me sirvió como punto de partida para preparar el clasificador binario de identidad con transferencia de aprendizaje.
Revisé el manejo de memoria porque me preocupaba que cargar el dataset completo saturara los recursos.
Tuve que revisar y corregir el código para que funcionara.
Verifiqué partes del flujo con comprobaciones pequeñas y sin entrenar el segundo modelo.
Aprendí que conviene especificar límites de recursos, separar entrenamiento de validación y evaluar críticamente las propuestas.
Con solo cuatro positivos, la augmentación no reemplaza disponer de más fotos reales.
En otra ocasión definiría desde el inicio cómo validar y pediría una ejecución de prueba acotada antes de un entrenamiento completo.
