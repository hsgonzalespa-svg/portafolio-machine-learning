# Documentación del análisis

## Objetivo

Decidir qué transacciones con tarjeta revisar o frenar para detener la mayor cantidad de dinero robado, considerando que cada alerta tiene un costo.

## Datos

- Fuente: Credit Card Fraud Detection, Worldline y Machine Learning Group de la Université Libre de Bruxelles (licencia Open Database). Copia verificada por huella SHA-256 en `src/descargar_datos.py`.
- 284,807 transacciones en 48 horas; 492 fraudes (0.17%).
- Variables: V1 a V28 (componentes principales, anonimizadas), monto en euros y segundos desde la primera transacción.
- Variables creadas: logaritmo del monto y hora del día.

## Partición

- Entrenamiento: día 1 (144,786 transacciones, 281 fraudes).
- Prueba: día 2 (140,021 transacciones, 211 fraudes).
- El umbral optimizado se elige solo con predicciones fuera de muestra del día 1 (validación cruzada estratificada de 5 partes).

## Modelos

| Modelo | Detalle |
| --- | --- |
| Regresión logística | Variables estandarizadas |
| Regresión logística con pesos | `class_weight="balanced"` |
| Gradient boosting | `HistGradientBoostingClassifier`, 300 iteraciones, tasa 0.05, 31 hojas, mínimo 50 casos por hoja |
| Gradient boosting con pesos | Igual, con `class_weight="balanced"` |
| Isolation Forest | 300 árboles, sin etiquetas |

Métrica principal: PR-AUC (average precision). También se reporta ROC-AUC.

## Reglas de alerta

Con *p* = probabilidad de fraude, *m* = monto y *c* = costo de revisar una alerta:

- Umbral fijo: alertar si *p* ≥ 0.5.
- Umbral optimizado: alertar si *p* ≥ *t*, con *t* que maximiza el ahorro neto en el día 1 (resultó 0.02).
- Pérdida esperada: alertar si *p* × *m* > *c*.
- Combinada: pérdida esperada o *p* ≥ 0.5.

Ahorro neto = monto de los fraudes alertados − *c* × número de alertas. Supuesto: una alerta revisada detiene el fraude completo.

## Incertidumbre

- Ahorro de cada regla: bootstrap de 1,000 remuestreos de las transacciones del día 2.
- Diferencia entre reglas: bootstrap pareado de 2,000 remuestreos (las mismas transacciones para ambas reglas).

## Supuestos

- Costo de revisar una alerta: 5 euros (sensibilidad con 1, 10 y 25).
- Un fraude detectado se recupera completo y uno no detectado se pierde completo.

## Limitaciones

- Dos días de datos: no se puede medir cómo envejece el modelo.
- Variables anonimizadas: no se puede explicar el modelo en términos de negocio.
- La calibración del tramo alto es algo optimista (0.77 promedio frente a 0.59 observado en el tramo de 0.5 a 0.9).
