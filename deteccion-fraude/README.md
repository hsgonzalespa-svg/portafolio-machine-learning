# Detección de fraude con tarjeta: cuándo vale la pena revisar una transacción

**Resultado:** con 285,000 transacciones reales (0.17% de fraude), un modelo de gradient boosting entrenado con el día 1 separa bien el fraude del día 2 (**PR-AUC 0.78**). Pero la ganancia más grande no está en el modelo sino en **la regla de alerta**: alertar cuando *probabilidad × monto* supera el costo de revisar detiene el **65% del dinero robado con 148 alertas**, frente a 60% con 179 alertas del umbral de 0.5 que trae cualquier librería. Son **unos 1,500 euros más de ahorro neto en un solo día**.

![Qué regla de alerta detiene más dinero](reports/figuras/reglas_de_alerta.png)

## Para quién es este proyecto

Un equipo de prevención de fraude o de riesgo operacional que tiene que decidir **qué transacciones frenar o revisar**, con pocas manos y sin molestar de más a los clientes honestos.

- [Notebook completo](notebooks/deteccion_fraude.ipynb) ([versión HTML para leer en el navegador](reports/deteccion_fraude.html))
- [Documentación del análisis](docs/documentacion_analisis.md): método, supuestos y limitaciones

## Datos

**Credit Card Fraud Detection** (Worldline y Machine Learning Group de la Université Libre de Bruxelles, licencia Open Database): 284,807 transacciones de clientes europeos en dos días de septiembre de 2013, de las que **492 son fraude**. Las variables V1 a V28 vienen anonimizadas (componentes principales) por confidencialidad; además están el monto, en euros, y el tiempo. Los datos no se suben al repositorio: corre `src/descargar_datos.py`.

## Qué hice

1. **Validación fuera de tiempo:** entreno con el día 1 y evalúo con el día 2, como en producción.
2. **Comparación de modelos para clases muy desbalanceadas:** regresión logística y gradient boosting, con y sin pesos para la clase rara, e Isolation Forest sin etiquetas. Métrica principal: **PR-AUC**, porque con 0.17% de fraude el ROC-AUC engaña.
3. **Calibración:** reviso que una probabilidad de 0.8 signifique cerca de 80% de fraude, porque la regla de costo la usa.
4. **Reglas de alerta según costo:** umbral de 0.5, umbral optimizado con validación cruzada, pérdida esperada frente al costo de revisar, y una regla combinada.
5. **Ahorro en dinero** de cada regla con intervalos bootstrap, y la diferencia entre reglas con bootstrap pareado.
6. **Sensibilidad** al costo de revisar (1, 5, 10 y 25 euros por alerta).
7. **Capacidad limitada:** cuánto dinero se detiene si el equipo solo puede revisar N alertas al día.

## Resultados

| Pregunta | Resultado |
| --- | --- |
| ¿Qué modelo separa mejor? (día 2) | Gradient boosting: PR-AUC 0.78 · logística con pesos 0.74 · Isolation Forest 0.16 · azar 0.002 |
| ¿Sirven los pesos para la clase rara? | No aquí: bajan el PR-AUC (0.78 a 0.75) y descalibran las probabilidades: donde el modelo con pesos dice 66% de fraude, el fraude real es 1.6% |
| Umbral de 0.5 | 179 alertas, 85% son fraude, detiene el 60% del dinero robado |
| Pérdida esperada mayor al costo de revisar | 148 alertas, detiene el **65%**; +1,499 euros de ahorro neto frente al umbral de 0.5 (IC pareado 272 a 3,522) |
| Regla combinada (pérdida esperada o probabilidad ≥ 0.5) | 238 alertas, detecta el 75% de los fraudes y el 66% del dinero |
| ¿Y si revisar cuesta 1, 10 o 25 euros? | La pérdida esperada gana al umbral de 0.5 en los cuatro escenarios |
| Equipo que solo revisa 100 alertas | Ordenar por pérdida esperada detiene el **61%** del dinero; por probabilidad, el 37% |

![Con pocas manos, ordenar por pérdida esperada](reports/figuras/capacidad_revision.png)

## Decisiones que vale la pena destacar

- **El umbral es una decisión de negocio, no del modelo:** se elige con el costo de dejar pasar un fraude (su monto) y el costo de revisar una alerta.
- **PR-AUC antes que ROC-AUC:** con 0.17% de fraude, hasta el Isolation Forest pasa 0.96 de ROC-AUC y sus alertas son casi todas falsas.
- **Validar en el tiempo:** partir al azar mezclaría ambos días y daría un resultado más optimista que el que vería el banco.
- **Decir lo que la regla deja pasar:** la pérdida esperada detecta solo el 41% de las transacciones fraudulentas, porque la mitad de los fraudes son de menos de 10 euros. Si eso importa, la regla combinada lo resuelve con 90 alertas más.

## Limitaciones

- Solo dos días de datos: no alcanza para ver cómo cambian los patrones de fraude en el tiempo.
- Las variables están anonimizadas, así que el modelo no se puede explicar en términos de negocio.
- El costo de 5 euros por alerta es un supuesto (por eso la sensibilidad).
- Los montos están en euros porque así vienen los datos.

## Cómo correrlo

```bash
pip install -r requirements.txt
python src/descargar_datos.py
python src/correr.py              # tablas y figuras (unos 20 segundos)
pytest tests
```

## Estructura

```
deteccion-fraude/
├── src/
│   ├── fraude.py             # modelos, reglas de alerta, ahorro, bootstrap y capacidad
│   ├── correr.py             # corre todo y guarda tablas y figuras
│   └── descargar_datos.py
├── notebooks/                # análisis explicado paso a paso
├── tablas/                   # modelos, calibración, reglas, sensibilidad y capacidad
├── reports/                  # notebook en HTML y figuras
├── docs/documentacion_analisis.md
└── tests/
```

**Herramientas:** Python (pandas, NumPy, scikit-learn, Matplotlib) · clasificación desbalanceada · decisiones según costo
