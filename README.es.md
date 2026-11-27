<p align="center">
  <a href="https://wundernn.io/connectome"><img src="docs/assets/wunder_banner.webp" alt="Wunder Fund — Global machine learning competition" width="720"></a>
</p>

<h1 align="center">
  <img src="docs/assets/wunder_logo.svg" alt="" width="34" align="top">
  Alpha Connectome — predicción del movimiento de precios con redes recurrentes bajo un presupuesto estricto de inferencia
</h1>

<p align="center">
  <a href="README.md">English</a> · <b>Español</b>
</p>

Mi solución para **[Alpha Connectome](https://wundernn.io/connectome)**, la competencia de *machine learning* que organizó
**[Wunder Fund](https://wundernn.io)** entre el 11 de septiembre y el 15 de noviembre de 2026. Participé en forma individual.

| | |
|---|---|
| **Puntaje final (leaderboard privado)** | **0,670513** (el mejor de mis tres envíos elegidos) |
| **Puesto final (leaderboard privado)** | **188.º de 1.448** (13 % superior) |
| **Puesto en el leaderboard público al cierre** | **200.º de 5.842** (3,4 % superior) |
| Mejor puntaje en el leaderboard público | 0,662340 |
| Envíos realizados | 86 (79 puntuados, 6 excedieron el tiempo, 1 error) |
| Experimentos medidos | más de 120 |

Este repositorio no es sólo el código. Es también **el diario de una competencia contado de forma pedagógica**: explica qué
significa cada técnica, por qué la probé, qué esperaba, qué pasó y qué aprendí. El catálogo completo de experimentos está en
[`docs/experimentos.md`](docs/experimentos.md).

---

## Índice
1. [La competencia](#1-la-competencia)
2. [El problema, explicado](#2-el-problema-explicado)
3. [Resultado](#3-resultado)
4. [La solución final, paso a paso](#4-la-solución-final-paso-a-paso)
5. [Cómo decidía: el método de validación](#5-cómo-decidía-el-método-de-validación)
6. [Lo que funcionó](#6-lo-que-funcionó)
7. [Lo que no funcionó](#7-lo-que-no-funcionó)
8. [Lo que descubrí sobre los datos](#8-lo-que-descubrí-sobre-los-datos)
9. [Ingeniería de inferencia: cada microsegundo cuenta](#9-ingeniería-de-inferencia-cada-microsegundo-cuenta)
10. [Aprendizajes](#10-aprendizajes)
11. [Estructura del repositorio y cómo reproducir](#11-estructura-del-repositorio-y-cómo-reproducir)
12. [Glosario](#12-glosario)
13. [Licencia](#13-licencia)

---

## 1. La competencia

[Wunder Fund](https://wundernn.io) es una firma de *trading* cuantitativo que organiza competencias abiertas de *machine learning*
sobre datos de mercado. **Alpha Connectome** (código interno `wnn33`) fue la tercera edición. El leaderboard público llegó a
**5.842 participantes** de todo el mundo, y hubo USDT 13.600 en premios para los 8 primeros del leaderboard privado.

Las reglas que más condicionaron el trabajo fueron estas:
- **Competencia de código.** No se suben predicciones: se sube un `.zip` con el código de inferencia y los pesos (máximo 20 MB), y la
  plataforma lo ejecuta sobre un test oculto, en un contenedor Linux sin internet.
- **Inferencia paso a paso y con estado.** El evaluador entrega las filas de a una, en orden, y el modelo tiene que responder antes de
  ver la siguiente. No se puede mirar el futuro.
- **Presupuesto de cómputo ajustado.** El test se procesa con 1 núcleo de CPU y 16 GB de RAM: 1.970 secuencias de 20.000 pasos, o sea
  **39,4 millones de llamadas**. El límite empezó en 4.200 s y en noviembre bajó, sin anuncio, a 3.720 s. Eso deja ≈ 94 µs por
  llamada para todo: el evaluador, Python y el modelo.
- **Sin datos externos** y **5 envíos por día**.
- **Dos leaderboards.** El público se calcula sobre una muestra del test y se ve durante la competencia. El privado, sobre otra
  parte, define el resultado. Al final cada participante elige **3 envíos** para la evaluación privada.

## 2. El problema, explicado

### Los datos
Cada **secuencia** son 20.000 pasos consecutivos de un mercado. En cada paso hay **112 números**:
- el **libro de órdenes** de dos instrumentos, `i0` e `i1`: los mejores precios y volúmenes a los que la gente está dispuesta a comprar
  (*bid*) y a vender (*ask*), en varios niveles de profundidad;
- información de **operaciones** (*trades*) de ambos instrumentos;
- **8 variables anónimas** (`a0`–`a7`) que el organizador no explica.

Los datos vienen sin limpiar: escalas muy distintas entre columnas (desvíos de 0,03 a 2,9) y picos de hasta 60 desvíos estándar.

### El objetivo
En cada paso hay que predecir dos números, `t0` y `t1`: **dos indicadores del movimiento futuro del precio de `i0`**. El organizador
no dice cómo se calculan. Los primeros 99 pasos de cada secuencia son de calentamiento y no se predicen.

Hay dos conjuntos con respuestas conocidas: *train* (10.607 secuencias) y *valid* (1.873). En *valid*, una **máscara oculta** marca
qué filas se puntúan: sólo ≈ 9 %, más densas donde el movimiento es grande.

### La métrica
Se usa la **correlación de Pearson ponderada global**, calculada por separado para `t0` y `t1` y promediada:

$$
\text{WP} = \frac{\sum_i w_i (y_i - \bar y_w)(\hat y_i - \bar{\hat y}_w)}{\sqrt{\sum_i w_i (y_i - \bar y_w)^2}\,\sqrt{\sum_i w_i (\hat y_i - \bar{\hat y}_w)^2}},
\qquad w_i = |y_i|
$$

- **Pearson** mide si la predicción sube y baja *junto* con la realidad. No importa la escala: predecir el doble de todo da el mismo
  puntaje.
- **Ponderada por |y|**: los momentos de movimiento grande pesan más. Acertar cuando no pasa nada vale poco.
- **Global**: es *una sola* correlación sobre todas las filas puntuadas de todas las secuencias, no un promedio por secuencia. Por eso
  importa que la predicción esté bien *calibrada entre secuencias*: si en una secuencia el modelo exagera y en otra se queda corto,
  la correlación global sufre aunque cada una por separado esté bien ordenada.
- Las predicciones y los valores reales se recortan a [−2, 2].

Como referencia, el *baseline* oficial sacaba 0,5935 en el público.

## 3. Resultado

<p align="center"><img src="docs/assets/progreso_es.svg" alt="Evolución del mejor puntaje público" width="820"></p>

| Etapa | Público |
|---|---|
| Baseline oficial | 0,5935 |
| Primera GRU (128×2) con pérdida ponderada | 0,6492 |
| + pesos según la máscara, normalización por secuencia, ancho 256 | 0,6563 |
| Ensamble de 2 semillas | 0,6588 |
| Destilación + recocido + entrenar con valid | 0,6602 |
| Ensambles de modelos finales con entrada estandarizada | 0,6609 |
| + corrector de árboles sobre el residuo | 0,6611 → 0,6619 |
| **Modelo único con énfasis en valid ×2 + corrector compilado en C** | **0,6623** |

**Puntaje final (privado) de los tres envíos elegidos:**

| Envío | Qué es | Público | **Final** |
|---|---|---|---|
| 81 | énfasis en valid ×2, semilla 50 | 0,661932 | **0,670513** |
| 69 | énfasis en valid ×2, semilla 45 | 0,662218 | 0,670154 |
| 74 | énfasis en valid ×2, semilla 42 | 0,662340 | 0,669849 |

Hay un detalle instructivo: **el envío con peor puntaje público de los tres fue el mejor en el privado.** Las diferencias de ±0,0005
entre semillas son ruido de muestreo del test (ver [§ 10](#10-aprendizajes)).

**Posición.**
- **Leaderboard público:** al cierre de la competencia quedé en el **puesto 200 de 5.842** (el 3,4 % superior).
- **Clasificación final:** se calcula sobre la parte privada del test y la tabla publicada incluye 1.448 participantes. Ahí terminé
  **188.º** (el 13 % superior), compitiendo solo: 32 de los 187 puestos de arriba fueron equipos.
- **En puntaje, la distancia es chica:** mi 0,6705 está al **97,1 % del primero** (0,6904), a 0,0037 del puesto 100 y a 0,0015
  del umbral del 10 % superior. La mediana de la tabla final fue 0,6603.

<p align="center"><img src="docs/assets/tabla_final_es.svg" alt="Clasificación final: puntaje según el puesto" width="820"></p>

## 4. La solución final, paso a paso

```mermaid
flowchart LR
    X["Fila t<br/>112 features"] --> N["Estandarización<br/>(media y desvío globales)"]
    N --> G["GRU 256×2 int8<br/>(estado h<sub>t</sub>)"]
    G --> S["Predicción S<sub>t</sub>"]
    S --> C["Corrector: 800 árboles<br/>sobre 459 features causales"]
    X --> C
    C --> Y["ŷ<sub>t</sub> = clip(a + b·S<sub>t</sub> + γ·r̂<sub>t</sub>, ±2)"]
```

La solución tiene dos piezas que corren juntas en cada paso: una **red recurrente** que "lee" la secuencia y un **corrector de
árboles** que ajusta la salida de la red.

### 4.1 El modelo principal: una GRU destilada
**Qué es una GRU.** Una *Gated Recurrent Unit* es una red neuronal que procesa una secuencia paso a paso y mantiene una **memoria
interna** (el *estado oculto*, un vector de 256 números). En cada paso combina la memoria con la fila nueva y decide qué olvidar y
qué recordar mediante unas "compuertas". Es ideal para este formato: el evaluador entrega una fila por vez y la GRU sólo necesita
su estado anterior para seguir. Uso 2 capas apiladas de 256 unidades.

**Cómo se entrena.**
1. **Entrada estandarizada.** A cada una de las 112 columnas le resto su media y la divido por su desvío, ambos calculados una vez
   sobre todo *train* (`configs/input_stats_wnn33.json`). Así todas quedan en escalas comparables.
2. **Retropropagación truncada (TBPTT).** Una secuencia de 20.000 pasos no entra entera en la memoria de la GPU al calcular
   gradientes. Entonces la recorro en trozos de 2.000 pasos, arrastrando el estado de un trozo al siguiente pero cortando el gradiente
   en el borde. Así el modelo aprende de dependencias largas sin explotar la memoria.
3. **Pérdida a medida de la métrica.** Uso un error cuadrático ponderado (wMSE) con estos ingredientes:
   - **peso |y| por fila**, igual que la métrica;
   - **peso q**: un modelo auxiliar aprende, a partir de x, la probabilidad de que una fila esté en la máscara de puntuación. Las filas
     "que probablemente se puntúan" pesan más (ver [§ 6](#6-lo-que-funcionó));
   - **normalización por secuencia**: cada secuencia aporta lo mismo a la pérdida, sin importar cuántas filas grandes tenga.
4. **Destilación de conocimiento.** Primero entreno un **maestro** más caro: un ensamble de una GRU y una red convolucional temporal
   (TCN), que no entraría en el presupuesto de inferencia. Lo entreno en 4 particiones (*folds*), de modo que cada secuencia de *train*
   recibe la predicción de un maestro que **no la vio** (predicciones *out-of-fold*). Después el **alumno** (la GRU final) aprende a
   imitar un 80 % al maestro y un 20 % a la etiqueta real (α = 0,8). El maestro aporta una señal más suave y menos ruidosa que la
   etiqueta sola.
5. **Calendario de aprendizaje en dos etapas.**
   - *Base:* tasa de aprendizaje *OneCycle* (sube y baja) hasta 1e-3, diseñada para 6 épocas pero cortada en la 4.
   - *Recocido:* 4 épocas más con una tasa que baja de 2e-4 a 0. "Terminar a tasa baja" asienta los pesos en un mínimo más estable.
6. **Datos de entrenamiento:** todo *train* más todo *valid*, con *valid* **repetido dos veces** e intercalado uniformemente en los
   lotes. El porqué está en [§ 6](#6-lo-que-funcionó): el test se parece más a *valid* que a *train*.

La configuración exacta de la etapa de recocido está en
[`configs/final/alumno_recocido_s50.yaml`](configs/final/alumno_recocido_s50.yaml).

**Exportación.** El modelo entrenado en PyTorch se exporta a **ONNX** con la celda GRU escrita en operaciones explícitas, y sus pesos
se **cuantizan a int8**: enteros de 8 bits en lugar de flotantes de 32. Eso reduce 4× los bytes y acelera la inferencia en CPU sin
pérdida medible de puntaje (−0,0001). En la plataforma corre con **ONNX Runtime** en un hilo, reutilizando los buffers de entrada y
salida entre llamadas.

### 4.2 El corrector de árboles
La GRU deja errores sistemáticos. Por ejemplo, ciertas combinaciones del valor actual del libro con la predicción reciente que la red
no termina de capturar. El corrector es un modelo de **gradient boosting** (LightGBM) que aprende a predecir ese **residuo**: la
diferencia entre la verdad y lo que dijo la GRU.

- **Features (459, todas causales):** la predicción S de la GRU; sus diferencias respecto de 1, 8 y 64 pasos atrás; su media móvil
  exponencial; los valores actuales de x; x rezagado 8, 64 y 256 pasos; y la posición dentro de la secuencia.
- **Modelo:** 800 árboles de profundidad 3 por target, ajustados sobre predicciones *out-of-fold* de la GRU en *train* más las filas
  puntuadas de *valid*.
- **Salida:** `ŷ = clip(a + b·S + γ·r̂, ±2)`, con γ = 0,5. Se aplica sólo la mitad de la corrección, porque el residuo es ruidoso y
  corregir de más empeora.
- **Ganancia:** +0,0010 en público.

El código de ajuste está en [`corrector/`](corrector/).

### 4.3 Por qué un solo modelo y no un ensamble
Promediar dos o tres GRU entrenadas con distintas semillas sumaba entre +0,0003 y +0,002. Pero un par con el corrector tardaba
3.681 s, y cuando el límite bajó a 3.720 s cuatro envíos así **excedieron el tiempo** (`RUN_TIMEOUT`). La solución final usa un solo
modelo, con más margen (≈ 2.200–2.800 s), y gana más por cómo usa *valid* que lo que perdía por no ensamblar.

## 5. Cómo decidía: el método de validación

Con 5 envíos por día y diferencias de milésimas, la pregunta central era **cómo saber si una idea mejora de verdad**.

1. **Validación local fuera de muestra.** Separé *valid* en tres partes:
   - **A_dev**, 636 secuencias que nunca entrenan nada: con ellas mido cada experimento;
   - **A_cal**, 300 secuencias para calibraciones auxiliares;
   - **B**, 937 secuencias **selladas**, que abrí una sola vez para confirmar a los finalistas.

   Sellar datos evita el error clásico de "afinar contra la validación hasta sobreajustarla".
2. **Comparaciones pareadas con intervalo de confianza.** Cada idea se compara contra su control *con la misma semilla*. El
   intervalo del 95 % sale de un *bootstrap* pareado por secuencia: remuestrear secuencias con reemplazo y recalcular la diferencia
   miles de veces. Si el intervalo cruza el cero, la mejora no está demostrada.
3. **Umbral de decisión fijado de antemano.** Antes de correr un experimento anotaba cuánto tenía que ganar para adoptarlo.
   Aprendí que **mejoras locales de ≤ 0,0005 no se trasladaban al público**: el umbral práctico quedó en ≈ +0,0007.
4. **Varias semillas.** Una sola corrida puede engañar: las ideas prometedoras se repetían con 3 semillas.
5. **Refutación independiente y reproducción.** Cada hallazgo importante pasaba por una revisión que intentaba **refutarlo**: buscar
   fugas de información del futuro, controles mal hechos, errores de unidades. Después se reproducía de forma independiente antes de
   gastar GPU o envíos. Así se descartaron varias "mejoras" que eran artefactos. Un ejemplo: una propuesta de normalización que usaba
   estadísticas de la secuencia completa, y por lo tanto miraba el futuro.
6. **Todo registrado.** Cada experimento, cada envío y cada decisión quedaron anotados con su número, para no repetir errores ni
   volver sobre ideas ya cerradas.

## 6. Lo que funcionó

| Técnica | Qué es | Por qué la probé | Qué esperaba | Resultado (público) |
|---|---|---|---|---|
| **Pesos q de la máscara** | Ponderar cada fila por la probabilidad, aprendida a partir de x, de que se puntúe | Sólo ≈ 9 % de las filas cuenta, y no al azar. Entrenar igual en todas desperdicia capacidad | Una mejora clara | **+0,0035**, la palanca más grande |
| **Normalización por secuencia** | Cada secuencia pesa lo mismo en la pérdida | Unas pocas secuencias con movimientos enormes dominaban el gradiente | Estabilidad | **+0,0018** |
| **Ancho 256** (vs 128) | Más unidades en la GRU | Más capacidad de memoria | Algo de mejora | **+0,0017** (más allá de 256, nada) |
| **Destilación OOF** | El alumno imita a un maestro que no vio esa secuencia | El maestro (GRU + TCN) era mejor, pero demasiado lento | Que el alumno herede parte de la ventaja | **+0,003** sobre el modelo único anterior: un solo alumno destilado superó al ensamble de 2 |
| **Recocido** | Terminar el entrenamiento a tasa de aprendizaje baja | El final del calendario cortado dejaba los pesos "a mitad de camino" | Un pequeño ajuste | **+0,001**, confirmado en 7 de 7 semillas |
| **Entrenar con valid** | Sumar *valid* a los datos de entrenamiento | Más datos, y del dominio de la máscara | Algo | **+0,0011** |
| **Ensamble de 2 semillas** | Promediar dos modelos iguales con distinta inicialización | Los errores no correlacionados se cancelan | +0,002 | **+0,0026** (satura en 3 modelos) |
| **Corrector de árboles** | Gradient boosting sobre el residuo de la GRU | La GRU dejaba un residuo con estructura | Poco, pero real | **+0,0010** |
| **Énfasis en valid ×2** | Repetir *valid* dos veces en cada época | Un experimento mostró que **el test se parece a valid** (ver abajo) | +0,001 | **+0,0006**. La dosis importa: ×1 0,6617 · **×2 0,6622** · ×4 0,6584 · ×8 0,6553 |

<p align="center"><img src="docs/assets/dosis_valid_es.svg" alt="Dosis del énfasis en valid" width="560"></p>

**El experimento de dominio.** Un clasificador separaba *train* de *valid* con un AUC de 0,995. En otras palabras: son **dos
dominios distintos**, probablemente distintos períodos o mercados. Para saber a cuál se parecía el test, entrené tres modelos
idénticos con la misma cantidad de secuencias: uno con *valid* y dos con *train*. Los tres fueron al leaderboard público:

| Entrenado con | Público |
|---|---|
| 1.873 secuencias de *valid* | **0,6525** |
| 1.873 secuencias de *train* (muestra A) | 0,6474 |
| 1.873 secuencias de *train* (muestra B) | 0,6487 |

Con los mismos datos y el mismo tamaño, *valid* ganó por +0,0045: **el test se parece a valid.** Gastar tres envíos en esta sonda fue
de las mejores decisiones de la competencia, porque de ahí salió la última mejora.

## 7. Lo que no funcionó

Más de 100 ideas no superaron el umbral. El detalle de cada una (qué es, por qué, qué esperaba, qué pasó) está en
[`docs/experimentos.md`](docs/experimentos.md). En resumen:

| Familia | Ideas probadas | Por qué no |
|---|---|---|
| **Arquitectura** | LSTM, minGRU, TCN, LRU, S4D, atención causal con caché, híbridos encadenados, GRU 320/384/512 de ancho, 4×128, segunda GRU a paso 4 | Todas igualaron o empeoraron a la GRU 256×2. **La meseta no era de capacidad** |
| **Pérdida** | Pearson como pérdida, pérdida global por lote, otros exponentes de \|y\|, pérdida sobre t0 ± t1, PCGrad | La wMSE con \|y\| y normalización por secuencia ya era la correcta para esta métrica |
| **Cabezas y tareas auxiliares** | Cabeza de colas, signo × magnitud, predecir el futuro de x o targets pasados, cabeza EMA | Sin ganancia: la red ya extraía esa información |
| **Entradas** | Transformaciones tanh, embeddings por tramos, bancos de medias móviles, posición, rezagos, max/min del libro, interacciones entre instrumentos, memoria por eventos | El modelo ya las aprendía solo |
| **Entrenamiento** | Dropout, weight decay, más épocas, TBPTT 5.000, otros lotes, SWA, Git Re-Basin, α decreciente | Ruido o empeora |
| **Maestros** | Maestro de 3 miembros, maestros bidireccionales (que ven el futuro), aprendizaje auto-supervisado | **Un maestro mejor no daba un alumno mejor** |
| **Post-procesado** | Recalibrar escala por secuencia, suavizar la predicción, especialista para la escala más difícil, segundo nivel GRU | La calibración ya era buena. Hasta con un oráculo, el techo era < +0,002 |
| **Dominio** | Fine-tune final sólo con valid, muestrear train por parecido a valid, dosis ×4 y ×8 | Sobreajuste al dominio de valid |

## 8. Lo que descubrí sobre los datos

Analizando los targets (sólo con datos del pack, como permiten las reglas) aparecieron estructuras que no estaban documentadas:

- **Tiempo de eventos.** El target sólo cambia cuando cambia el primer precio del libro de `i0` (99,997 % de las veces). Entre eventos
  queda constante.
- **Una grilla discreta.** Cada target es exactamente *escala × entero*, con 4 escalas posibles por secuencia (≈ 0,125, 0,241, 0,469 y
  0,657). La escala se puede adivinar en un ≈ 80–86 % de los casos con los primeros 99 pasos.
- **La escala gruesa es el punto débil.** Las secuencias con escala 0,657 pesan el **47 % de la métrica** y ahí la correlación es de
  sólo 0,46, contra 0,73–0,82 en las demás. Un modelo especialista para ese grupo no mejoró: la dificultad parece intrínseca.
- **La edad del evento importa.** La correlación cae de 0,82 justo después de un evento a 0,40 cuando pasaron más de 256 pasos sin
  cambios.
- **El techo de un modelo causal.** En un diagnóstico (no desplegable), darle al modelo k filas de futuro sube el puntaje así:
  0,6977 (k = 0) → 0,6998 (1) → 0,7065 (4) → 0,7229 (16) → 0,7577 (64). La información está a 16–64+ pasos en el futuro, y
  ningún modelo que sólo mira el pasado la puede recuperar.

## 9. Ingeniería de inferencia: cada microsegundo cuenta

Con ≈ 94 µs por llamada para todo, la velocidad era parte del modelo:

| Pieza | Costo por llamada (plataforma) |
|---|---|
| GRU 256×2 int8 en ONNX Runtime | ≈ 49 µs (incluye el costo fijo del evaluador y de Python) |
| Corrector de árboles en numpy | +22 a 27 µs |
| **Corrector compilado en C** | **≈ +5 µs** |

- **Corrector en C.** La versión en numpy hacía ≈ 20 llamadas pequeñas por fila, y el costo fijo de cada llamada dominaba. Lo reescribí
  como una sola función en C, que se compila con `gcc` al iniciar (el contenedor oficial lo trae) y se llama mediante `ctypes`, con
  autoverificación contra la versión original. Si la compilación falla, cae a una versión con **numba** y, si eso falla, a numpy, con
  salidas idénticas en los tres casos. Ahorró ≈ 17–22 µs por llamada, del orden de 700 s sobre el test completo (estimado).
- **Lo que no rindió:**
  - escribir la GRU en numpy, numba o torch CPU (ONNX Runtime con int8 fue entre 2,5 y 13 veces más rápido);
  - cuantizar a 4 bits;
  - fusionar ensambles en grafos bloque-diagonales;
  - la LSTM nativa de ONNX Runtime.
- **La lección de noviembre.** El límite bajó de 4.200 a 3.720 s sin anuncio. Cuatro envíos que antes entraban con margen excedieron
  el tiempo. **Hay que medir en la plataforma y dejar margen**, porque la velocidad del host variaba hasta 1,9× entre corridas.

## 10. Aprendizajes

<p align="center"><img src="docs/assets/semillas_es.svg" alt="Dispersión entre semillas" width="820"></p>

1. **Elegir por semilla es elegir ruido.** La misma receta con 13 semillas distintas dio públicos entre 0,6611 y 0,6623, un rango de
   0,0012: mayor que casi cualquier mejora que medí. Y el orden del público no se mantuvo en el privado.
2. **El dominio importa más que la arquitectura.** Ninguna de las ≈ 15 arquitecturas probadas superó a una GRU simple. En cambio,
   entender *a qué se parece el test* y cuánto peso darle a *valid* sí movió el puntaje.
3. **La validación local tiene que ser parecida al objetivo, y aun así engaña en los márgenes.** Mi validación local (≈ 0,699) estaba
   lejos del público (≈ 0,662). Las diferencias de la misma familia se trasladaban bien, pero las ganancias ≤ 0,0005 no.
4. **Las restricciones de inferencia son restricciones de diseño.** Un modelo que no entra en tiempo vale cero. Medir, dejar margen y
   tener rutas de respaldo fue tan importante como la precisión.
5. **Refutar antes de creer.** Los hallazgos más llamativos eran, a menudo, fugas de futuro o errores de medición. Intentar romper cada
   resultado antes de usarlo ahorró envíos y semanas.
6. **Lo que no encontré.** La distancia con la cabeza (≈ 0,015 en el leaderboard público y 0,020 en la clasificación final) no se explicó con ninguna de las ideas
   medidas. Lo más probable es que esté en una representación de los datos o en un uso del dominio que no descubrí.

## 11. Estructura del repositorio y cómo reproducir

```
├── src/alfa_connectome/     paquete: datos (lectura por row group, folds), métrica, modelos (GRU, TCN, LRU, atención…),
│                            entrenamiento (train_wnn33.py), destilación, exportación ONNX/int8, empaquetado
├── configs/                 estadísticas de entrada, folds, particiones de valid y la receta final
├── corrector/               preparación de filas, ajuste y armado del corrector de árboles (scripts de referencia)
├── scripts/                 predicción por partición, maestro OOF, pesos q, comparaciones pareadas, medición de tiempo, smoke test
├── submission/              el envío final tal cual se evaluó: solution.py + pesos int8 + corrector
├── tests/                   tests de equivalencia (entrenamiento vs paso a paso vs ONNX), métrica y empaquetado
└── docs/                    catálogo de experimentos e imágenes
```

**Requisitos.** Python 3.11 y el entorno de `environment.yml` (PyTorch con CUDA para entrenar; numpy y onnxruntime para inferir).
**Los datos de la competencia no se incluyen**, porque son del organizador. Hay que descargar el *starter pack* desde
[wundernn.io](https://wundernn.io/connectome) y ubicarlo en `data/raw/wnn33/wnn_connectome_starterpack/`.

Cómo se arma la solución, a grandes rasgos:
1. Folds y estadísticas de entrada: `python -m alfa_connectome.data folds33 …` y `scripts/estadisticas_entrada.py`.
2. Pesos q de la máscara: `scripts/ajustar_q.py`.
3. Maestro GRU + TCN por fold y sus predicciones *out-of-fold*: `alfa_connectome.train_wnn33` y `scripts/predecir_maestro_oof.py`.
4. Alumno: etapa base y recocido con `alfa_connectome.train_wnn33` (ver `configs/final/`), exportación a ONNX int8 incluida.
5. Corrector: `corrector/preparar_filas.py` → `corrector/ajuste_final48.py` → `corrector/armar_paquete.py`.
6. Verificación local del paquete: `scripts/smoke_test_submission.py submission.zip --data …/valid.parquet`.

El envío de [`submission/`](submission/) se puede ejecutar directamente con el evaluador oficial del *starter pack*.

**Una nota sobre el código.** Es código de investigación escrito durante la competencia, con comentarios en español. Las referencias
del estilo "constructor N", "EN" (por ejemplo E112) o "R15.x" son identificadores de tareas, experimentos y decisiones de mi bitácora
de trabajo, que dejé para conservar la trazabilidad. El paquete incluye muchas variantes experimentales que no forman parte de la
solución final; la receta final está en `configs/final/`.

## 12. Glosario

| Término | Significado |
|---|---|
| **AUC** | Área bajo la curva ROC: 0,5 es azar, 1,0 es separación perfecta |
| **Bootstrap pareado** | Remuestrear las mismas secuencias para dos modelos y medir cuánto varía la diferencia entre ellos |
| **Causal** | Que sólo usa información del pasado y del presente, nunca del futuro |
| **Destilación** | Entrenar un modelo chico (alumno) para imitar a uno grande (maestro) |
| **Dominio** | La "población" de la que vienen los datos. Si train y test vienen de dominios distintos, lo aprendido puede no trasladarse |
| **Ensamble** | Promedio de varios modelos |
| **Época** | Una pasada completa por los datos de entrenamiento |
| **GRU** | *Gated Recurrent Unit*: red recurrente con compuertas que deciden qué recordar |
| **Gradient boosting** | Suma de muchos árboles de decisión chicos, cada uno corrigiendo los errores de los anteriores |
| **int8 / cuantización** | Guardar los pesos como enteros de 8 bits en lugar de flotantes de 32: más chico y más rápido |
| **Leaderboard público / privado** | Clasificación visible durante la competencia (muestra del test) / clasificación final (otra parte del test) |
| **OneCycle** | Calendario de tasa de aprendizaje que sube y después baja |
| **ONNX / ONNX Runtime** | Formato estándar de modelos y motor optimizado para ejecutarlos |
| **OOF (*out-of-fold*)** | Predicción hecha por un modelo que no vio ese dato al entrenar |
| **Recocido** | Terminar el entrenamiento con tasa de aprendizaje baja para estabilizar los pesos |
| **Residuo** | Diferencia entre el valor real y la predicción |
| **Semilla** | Número que fija la aleatoriedad del entrenamiento: distintas semillas dan modelos ligeramente distintos |
| **TBPTT** | Retropropagación truncada en el tiempo: entrenar una secuencia larga por trozos |
| **TCN** | Red convolucional temporal: mira una ventana fija del pasado con convoluciones |
| **wMSE** | Error cuadrático medio ponderado |

## 13. Licencia

El código y la documentación de este repositorio se publican bajo la [licencia MIT](LICENSE). El nombre, el logo y la imagen de
Wunder Fund pertenecen a Wunder Fund y se usan sólo para identificar la competencia; no están cubiertos por esa licencia. Los datos
de la competencia no se incluyen.
