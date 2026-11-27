# Catálogo de experimentos

[English](experiments.md) · **Español** · [← volver al README](../README.es.md)

Este es el registro de todo lo que probé durante la competencia, agrupado por familia. De cada idea cuento qué es, por qué la probé,
qué esperaba, qué pasó y qué decidí.

**Cómo leer los números:**
- **Δ A_dev** es la diferencia contra el control en mi validación local: 636 secuencias de *valid* que nunca entrenaron nada. Entre
  corchetes, el intervalo de confianza del 95 % por *bootstrap* pareado. Si el intervalo cruza el cero, la mejora no está demostrada.
- **Público** es el puntaje en el leaderboard público de la competencia.
- El umbral práctico para adoptar algo fue **≈ +0,0007 en A_dev**: las ganancias locales de ≤ 0,0005 no se trasladaban al público.
- "3 semillas" significa que el experimento se repitió con 3 inicializaciones distintas, comparando cada una contra su control con la
  misma semilla.

---

## 1. Punto de partida y pérdida

| Experimento | Qué es y por qué | Esperaba | Resultado | Veredicto |
|---|---|---|---|---|
| **Baseline oficial** | El modelo de ejemplo del organizador | Referencia | Público 0,5935 | Punto de partida |
| **GRU 128×2 con wMSE** | Red recurrente de 2 capas con error cuadrático ponderado por \|y\|, igual que la métrica | Superar con claridad al baseline | Público **0,6492** (+0,056) | Base de todo lo demás |
| **Pesos q (densidad de la máscara)** | Sólo ≈ 9 % de las filas se puntúa, y la máscara depende de x (un clasificador la predice con AUC 0,85–0,88). Ponderé cada fila por su probabilidad estimada de puntuarse | Concentrar el aprendizaje donde se mide | A_dev +0,0029 [+0,0012; +0,0047]; público **+0,0035** | ✅ Adoptado |
| **Normalización por secuencia** | Cada secuencia aporta lo mismo a la pérdida, en lugar de pesar por cantidad y tamaño de sus filas | Evitar que unas pocas secuencias extremas dominen | A_dev +0,0018; público **+0,0018** | ✅ Adoptado |
| Quitar la normalización (masa global por lote) | Lo contrario: pesar como la métrica global | Alinear con la métrica | −0,0018 / −0,0015 | ❌ La normalización era mejor |
| Pearson como pérdida | Optimizar directamente la correlación dentro de cada lote | Alinear pérdida y métrica | Colapso (0,0003) | ❌ Inestable |
| Pearson global exacta, sólo en la cabeza | Calcular la correlación sobre todo el conjunto en dos pasadas | Evitar el ruido por lote | Sin ganancia (E83: −0,0004) | ❌ |
| Exponente de \|y\| en los pesos (0,75 / 1,25) | ¿Conviene ponderar más o menos que la métrica? | Quizás suavizar ayude | −0,0002 / +0,0000 | ❌ \|y\|¹ es el correcto |
| Pérdida sobre S = t0 + t1 y D = t0 − t1 | Los targets tienen estructura espejo: modelar suma y diferencia | Separar señal común y diferencial | −0,0002 a −0,0008 | ❌ |
| PCGrad (proyección de gradientes en conflicto) | Por si t0 y t1 "tiran" en direcciones opuestas en el tronco común | Menos interferencia | Coseno medio +0,42 (no hay conflicto); −0,0009 | ❌ |
| Reponderación de colas | Más peso a las filas con \|y\| grande | Mejor en lo que más pesa | +0,0010 [0; +0,0022] | ❌ Débil, no sostenido |
| Piso de q 0,05 (vs 0,25) | Dejar que las filas improbables pesen casi cero | Más foco | Negativo | ❌ |

## 2. Arquitectura y capacidad

La pregunta era si un modelo más grande o de otra familia rendía más. La respuesta fue no: **la meseta no era de capacidad.**

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| **GRU 256×2** (vs 128×2) | Duplicar el ancho | Público **+0,0017** | ✅ Adoptado |
| GRU 384×2 | Más ancho | −0,0001 [−0,0015; +0,0015] | ❌ |
| GRU 512×2 destilada | Diagnóstico de capacidad | +0,0003 [−0,0003; +0,0009] | ❌ |
| GRU 320×2 (el máximo que entraba en tiempo) | Usar el margen de tiempo ganado | −0,0011; sobreajusta durante el recocido | ❌ |
| GRU 4×128 | Más profundidad con los mismos bytes | −0,0004 | ❌ |
| GRU de 1 capa (256×1) | Más rápida (0,55× del costo) | −0,0013 | Reserva de seguridad |
| 256 → 192 | Segunda capa más angosta | ≈ igual, −19 % de bytes | Variante rápida |
| LSTM 224×2 | La otra recurrente clásica | = GRU en A_dev; par mixto peor en público | ❌ |
| minGRU | GRU simplificada, paralelizable | −0,0094 | ❌ |
| TCN (red convolucional temporal) | Convoluciones causales con campo receptivo de 256 | −0,004 como alumno; sí sirvió como **maestro** | ❌ como alumno |
| LRU y S4D | Recurrencias lineales diagonales ("state space models") | 0,6959 vs 0,6986 de la GRU | ❌ |
| Atención causal con caché (ventanas de 64 y 128) | Un *transformer* chico sobre la historia reciente | 0,6939–0,6974; todo par con GRU empeora | ❌ |
| Familias encadenadas (LRU→GRU, LSTM→GRU…) | Combinar familias en profundidad | ≈ GRU; LSTM→GRU peor en público | ❌ |
| Familias en paralelo | Ensambles de familias distintas | +0,00003 a +0,00005 | ❌ La familia no aporta diversidad útil |
| Segunda GRU a paso 4 | Una GRU que mira la secuencia diezmada por 4, para capturar escalas largas barato | Sola −0,043; mezclada −0,003 | ❌ |

## 3. Entradas y features

Idea general: darle a la red información que quizás no extraía sola.

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| **Estandarización global** | Restar media y dividir por desvío por columna | +0,0002 (3/3 semillas positivas), mejor en público | ✅ Adoptado |
| Transformación tanh | Recortar suavemente los picos de 60 desvíos | −0,0001 | ❌ Los picos no "ciegan" al modelo (verificado) |
| Embedding numérico por tramos | Representar cada número con una codificación por intervalos | +0,0001 | ❌ |
| Banco de medias móviles | EMAs de varias escalas como entradas | ±0,001 | ❌ |
| Posición en la secuencia (t/20.000) | Por si el comportamiento cambia a lo largo de la secuencia | +0,0001 | ❌ |
| Rezagos exactos (8/64/256) | Valores pasados explícitos | −0,0002 a −0,0004 | ❌ |
| Max(bid) / min(ask) por instrumento | Resúmenes del libro | −0,0001 | ❌ |
| Interacciones cruzadas i1 → i0 | Productos rezagados entre instrumentos | −0,0001 | ❌ |
| Memoria en reloj de eventos | Historia de los últimos 8 cambios de precio y su duración | −0,0006 | ❌ |
| Reconstrucción de un precio latente | Estimar un precio "oculto" a partir del libro | Las features causales no superaron a los controles | ❌ |
| Simetría espejo bid ↔ ask | ¿Invertir el libro equivale a intercambiar t0 y t1? | Correlación −0,11 / −0,37 (no existe) | ❌ Conocimiento, no palanca |

## 4. Cabezas de salida y tareas auxiliares

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| Cabeza de colas | Una salida extra especializada en movimientos grandes | Prometía +0,0018 en la GRU 128; en el alumno destilado −0,0007 / −0,0008 | ❌ |
| Signo × magnitud | Predecir por separado la dirección y el tamaño | +0,0000 | ❌ |
| Futuro de x como tarea auxiliar | Que la red también prediga resúmenes futuros de x | −0,0002 | ❌ |
| Targets pasados / futuros como tarea auxiliar | y en t−128, t−256, t+64 | −0,0002 | ❌ |
| Cabeza EMA aprendible | Suavizar la salida con un coeficiente entrenable | −0,0002 | ❌ |
| Cabeza lenta + rápida | Dos componentes con memorias distintas | −0,0002 a −0,0004 | ❌ |

## 5. Destilación y maestros

La destilación fue de las palancas que más rindieron. Mejorar al maestro, en cambio, no se trasladó al alumno.

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| **Destilación OOF, maestro GRU + TCN** | El alumno imita las predicciones *out-of-fold* de un ensamble que no entra en tiempo | +0,0021 [+0,0008; +0,0035] y +0,0028 [+0,0014; +0,0042] (dos semillas) | ✅ Adoptado |
| **α = 0,8** (80 % maestro, 20 % etiqueta) | Cuánto confiar en el maestro | Con α 0,8 la ganancia sobre la base sube a +0,0031; α = 1 (imitación pura) da −0,0016 frente a α 0,8 | ✅ La etiqueta aporta |
| Maestro de una sola GRU | Maestro más simple | +0,0013 n.s.; el control permutado −0,0022 | ❌ El maestro debe ser un ensamble |
| Maestro de 3 miembros | Maestro más fuerte (+0,0020 en OOF) | Alumno −0,0004 [−0,0008; +0,0001] en 3 semillas | ❌ Un maestro mejor no da un alumno mejor |
| α decreciente 0,8 → 0,2 | Soltar al maestro al final | −0,0032 | ❌ |
| α reducido en las colas | Confiar más en la etiqueta donde \|y\| es grande | −0,0026 | ❌ |
| Peso uniforme en el término de destilación | Sin ponderar por \|y\|·q | −0,0004 en 3 semillas | ❌ |
| Destilación de representación (maestros bidireccionales) | Un maestro que ve el futuro (WP 0,95–0,99) enseña sus estados internos | Ambiguo en la GRU 128; +0,0001 en la receta final | ❌ |
| *Born-again* (alumno de sus propios alumnos) | Re-destilar del promedio de los alumnos | ±0,0001 | ❌ |
| Inicialización auto-supervisada | Pre-entrenar sin etiquetas | +0,0006 [−0,0007; +0,0019] | ❌ |
| Maestro suavizado | Suavizar las predicciones del maestro | −0,024: la etiqueta suavizada miraba el futuro | ❌ |

## 6. Calendario de entrenamiento y regularización

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| **OneCycle cortado (época 4 de 6)** | Calendario de 6 épocas, guardando la 4 | Junto con el ancho 256: +0,0020 en A_dev | ✅ Adoptado |
| **Continuación recocida** | 4 épocas más con tasa 2e-4 → 0 | +0,0008 [+0,0002; +0,0013] en 3 semillas; confirmada en 7/7 semillas en la partición sellada | ✅ Adoptado |
| SWA (promedio de pesos de varias épocas) | Promediar *checkpoints* | +0,0007; el control sin promediar daba lo mismo: lo que ayudaba era **terminar a tasa baja** | Llevó al recocido |
| Más épocas tras el recocido | Entrenar más | −0,0000 | ❌ |
| Una época estable antes del recocido | Variante del calendario | −0,0000 | ❌ La línea de calendarios se agotó |
| Dropout 0,1 / 0,2 · weight decay 1e-3 | Regularización clásica | Ruido (±0,001) | ❌ |
| Lote 16 / 64 (vs 32) | Tamaño de lote | −0,0002 / −0,0005 | ❌ |
| TBPTT 5.000 (vs 2.000) | Trozos de retropropagación más largos | +0,0000 | ❌ El largo del trozo no limita |
| Git Re-Basin + promedio de pesos | Alinear neuronas entre modelos y promediarlos | −0,012 a −0,064 | ❌ Barrera de pérdida |

## 7. Ensambles

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| **Ensamble de 2 semillas en un grafo** | Dos GRU promediadas, ejecutadas en un solo grafo ONNX | Público **+0,0026** | ✅ Usado hasta octubre |
| Trío | Tres semillas | +0,00001 sobre el par en público | Al borde del tiempo |
| Curva de 1 a 7 semillas | ¿Cuánto rinden más miembros? | 1→3: +0,00045; 3→7: +0,00013 | Satura en 3 |
| Dos alumnos con la misma semilla | Control de diversidad | Sin ganancia | Usar semillas distintas |
| Puerta del segundo miembro (cada 2 o 4 pasos) | Ahorrar tiempo ejecutando un miembro a media tasa | −0,0033 / −0,0086 | ❌ |
| Mezcla de recetas distintas | Combinar modelos entrenados de otra forma | +0,0002 (otra semilla, +0,0001) | ❌ Bajo el umbral y al doble de costo |
| Pesos de mezcla ajustados | Optimizar los pesos del promedio | No se trasladan | Pesos iguales |

## 8. Uso de valid y dominio

La familia que cambió el final de la competencia.

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| **Entrenar con todo valid** | Sumar las 1.873 secuencias de *valid* | Público +0,0011 | ✅ Adoptado |
| **Clasificador de dominio** | ¿Se distingue *train* de *valid*? | AUC 0,995: son dominios distintos | Diagnóstico clave |
| **Sonda pública de dominio** | Tres modelos iguales entrenados con 1.873 secuencias de *valid* o de *train* | valid 0,6525 vs train 0,6474 / 0,6487 | **El test se parece a valid** |
| **Énfasis en valid** | Repetir *valid* en cada época, intercalado | ×1 0,6617 · **×2 0,6622 / 0,6623** · ×4 0,6584 · ×8 0,6553 | ✅ ×2 adoptado |
| Máscara real vs q̂ en todas las filas de valid | Supervisar sólo las filas puntuadas o todas con pesos q | 0,652337 vs 0,652531 (empate) | Indistinto |
| Fine-tune final sólo con valid | 3 épocas a tasa baja únicamente con *valid* | −0,0006 / −0,0015 | ❌ Con valid ya en el entrenamiento, no suma |
| Muestreo de train por parecido a valid | Elegir secuencias de *train* según su probabilidad de "parecer valid" | Público 0,6594 (−0,003) | ❌ |
| Muestreo por masa de la secuencia | Sortear más seguido las secuencias que más pesan en la métrica | −0,0026 | ❌ |
| Adaptación con máscara real (A_cal) | Ajuste fino con las filas puntuadas | +0,0006 [−0,0015; +0,0027] | ❌ |

## 9. Corrector y post-procesado

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| **Corrector de árboles sobre el residuo** | Gradient boosting que predice el error de la GRU con features causales | Sonda inicial +0,0007 (permutados ≤ −0,0001); público +0,0002 ajustado en A_cal y **+0,0009 ajustado en train OOF + valid** | ✅ Adoptado |
| Cantidad de árboles (200 / 400 / 600 / 800) | Curva de capacidad | 0,661638 / 0,661809 / 0,661889 / **0,661914** | 800 |
| Remuestreo R2000 (vs R1000) | Más filas por secuencia en el ajuste | 0,661894 (= R1000) | Techo del corrector |
| Corrector más grande, elegido en A_dev | La mejor de ~70 configuraciones locales | Público −0,0002 | ❌ No se trasladó |
| γ = 1,0 (vs 0,5) | Aplicar la corrección completa | Público 0,661536 vs 0,661737 (−0,0002) | ❌ Medio paso es mejor |
| Filas de valid ×3 en el ajuste | Más peso al dominio del test | Público 0,661562 vs 0,661644 (−0,0001) | ❌ |
| Features de contexto largo | Niveles y tendencias de cientos de pasos | Negativo: los árboles memorizan la "huella" de cada secuencia | ❌ |
| Corrector con edad del evento | Sumar el tiempo desde el último cambio de precio | −0,00006 | ❌ |
| Corrector reajustado sobre el alumno final | Ajustar sobre una réplica del modelo desplegado | −0,0007 | ❌ |
| Segundo nivel GRU | Una GRU chica sobre las salidas | Público 0,661783 vs 0,661809 | ❌ |
| Correctores lineales (ridge con memoria) | Corrección lineal del residuo | −0,009 a −0,013 | ❌ |
| Intercepto / escala por secuencia | Recalibrar cada secuencia con estadísticas causales | −0,05 a −0,07 | ❌ La calibración ya era buena |
| Recalibración con y rezagado | Usar el target realizado (con retraso) para recalibrar | Techo con oráculo: +0,0013 / +0,0018 | ❌ No justifica |
| Suavizar dentro de la época de un evento | Promediar la predicción entre cambios de precio | −0,0015 a −0,042 | ❌ La información intra-evento sí sirve |
| Especialista para la escala 0,657 | Modelo afinado sólo para el grupo más difícil, elegido con un clasificador causal (86 % de exactitud) | −0,0001 (oráculo −0,0002) | ❌ La dificultad es intrínseca |

## 10. Diagnósticos de la estructura del problema

No son mejoras, pero explican el techo:

| Diagnóstico | Resultado |
|---|---|
| Ver k filas del futuro (no desplegable) | k = 0 / 1 / 4 / 16 / 64 → 0,6977 / 0,6998 / 0,7065 / 0,7229 / 0,7577. La señal está a 16–64+ pasos en el futuro |
| Modelo bidireccional (ve toda la secuencia) | WP 0,95–0,99: el target es función de ≈ 100–300 pasos futuros |
| Tiempo de eventos | El target cambia sólo cuando cambia el primer precio de i0 (99,997 %) |
| Grilla discreta | y = escala × entero, con 4 escalas por secuencia |
| Peso por escala | La escala 0,657 pesa el 47 % de la métrica, con WP 0,46 (las demás 0,73–0,82) |
| WP según la edad del evento | 0,82 (recién cambiado) → 0,40 (> 256 pasos sin cambios) |
| Signo conjunto | t0 y t1 nunca son ambos ≥ 0 en la misma fila; imponerlo no mejora |

## 11. Ingeniería de inferencia

| Experimento | Qué es | Resultado | Veredicto |
|---|---|---|---|
| **int8 dinámico con celda explícita** | Cuantizar la GRU a enteros de 8 bits | −0,0001 de puntaje, mucho más rápida | ✅ Adoptado |
| **Ensamble en un grafo "split"** | Varios miembros en un solo grafo ONNX | Más barato que sesiones separadas | ✅ (mientras se usaron pares) |
| **Corrector sin ramas** | Árboles evaluados como tablas, sin `if` | 3.513 → 3.227 s con resultados idénticos | ✅ |
| **Corrector compilado en C (ctypes), con respaldo numba → numpy** | Una sola llamada compilada por fila | 27 → ≈ 5 µs por llamada; equivalencia exacta | ✅ Adoptado |
| GRU en numpy / numba / torch CPU | Evitar ONNX Runtime | 76–393 µs vs 24–30 µs de ORT int8 | ❌ |
| int4, grafo bloque-diagonal, LSTM nativa de ORT | Alternativas de *runtime* | Todas más lentas | ❌ |
| Llamar a la API C de ORT directo | Saltear el *wrapper* de Python | Ruido (23,2 vs 24,3 µs) | ❌ No hay sobrecarga que recuperar |
| Par + corrector con límite de 3.720 s | El mejor modelo de septiembre | `RUN_TIMEOUT` (4 veces) | ❌ Se pasó a modelo único |
