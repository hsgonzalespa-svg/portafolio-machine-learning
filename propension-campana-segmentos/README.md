# ¿A quién ofrecerle la próxima campaña? Segmentación, propensión y decisión con ganancia

**Resultado:** la campaña piloto contactó a todos los clientes y perdió dinero (−1,318 unidades monetarias por cada 1,000 clientes). Un modelo de propensión **LightGBM calibrado** (AUC 0.91 en prueba) contacta solo al **17%** de la base, capta el **65%** de las respuestas y lleva la misma campaña a **+578 por cada 1,000 clientes** (IC 95%: +342 a +833). La segmentación con **K-means** encuentra 4 grupos: el más valioso, *Premium por catálogo*, es el 31% de los clientes y el 62% del gasto.

![Curva de ganancia y captura](reports/figuras/curva_ganancia.png)

## Para quién es este proyecto

Un equipo de CRM, Customer Analytics o Trade Marketing de una empresa de consumo que necesita **decidir a quién contactar en una campaña con presupuesto limitado** y **entender quiénes son sus clientes**. Muestra el proceso completo de machine learning, no solo el modelo:

- [Notebook completo](notebooks/propension_campana_segmentos.ipynb) ([versión HTML para leer en el navegador](reports/propension_campana_segmentos.html))
- [Documentación del análisis](docs/documentacion_analisis.md): decisiones de método, validación, supuestos y limitaciones
- [Lista de campaña](data/processed/lista_campana.csv): probabilidad y decisión por cliente
- [Preguntas de entrevista](preguntas_entrevista.md)

## Datos

Caso público de **iFood** usado en su proceso de selección de analistas: 2,240 clientes de una cadena de alimentos, con datos del hogar, gasto en 2 años por categoría (vino, carne, pescado, frutas, dulces, oro), compras por canal (web, catálogo, tienda), compras con oferta, respuesta a 5 campañas anteriores y `Response`, la respuesta a la campaña piloto. El caso fija un costo de 3 por contacto y un ingreso de 11 por respuesta. Los datos no se suben al repositorio: corre `src/descargar_datos.py`.

## Qué hice

1. **Calidad de datos:** encontré 182 clientes duplicados (mismo cliente con dos ID, que habrían filtrado información entre entrenamiento y prueba), años de nacimiento imposibles y un ingreso de relleno. Usé **Isolation Forest** para detectar anomalías y comprobé que lo extremo no es error: son los mejores clientes.
2. **Feature engineering:** 32 variables de valor, mix de categorías, mix de canal, sensibilidad a ofertas y relación con la marca.
3. **Segmentación no supervisada:** comparé K-means, jerárquico (Ward) y mezcla gaussiana; elegí k con silueta, Davies-Bouldin, BIC y **estabilidad bootstrap** (ARI).
4. **Modelos supervisados:** regresión logística, random forest, gradient boosting y LightGBM, comparados con **validación cruzada anidada** contra una regla de negocio. Ajuste de hiperparámetros con búsqueda aleatoria y pipelines de scikit-learn sin fuga de información.
5. **Ablación:** medí cuánto aportan las variables creadas y el segmento (calculado dentro de cada pliegue).
6. **Calibración** (Platt vs isotónica) porque la decisión usa un umbral de probabilidad.
7. **Evaluación final** en un 20% de prueba intacto, con intervalos bootstrap.
8. **Decisión:** contactar si `p × 11 − 3 > 0`; curva de ganancia, comparación con 3 políticas y sensibilidad a costo e ingreso.
9. **Explicabilidad:** SHAP global, de dependencia y por cliente, contrastado con importancia por permutación.
10. **Robustez:** modelo sin la variable con riesgo de fuga, prueba con los clientes más nuevos y desempeño por segmento.

## Resultados

| Pregunta | Resultado |
| --- | --- |
| Mejor modelo (validación anidada) | LightGBM, gradient boosting y logística empatan (AUC ≈ 0.90, PR-AUC ≈ 0.66); la regla de negocio llega a AUC 0.79 |
| Prueba final | AUC 0.91 (IC 0.88 a 0.94) · PR-AUC 0.69 · el 10% con más probabilidad responde 4.5 veces el promedio |
| Aporte del feature engineering | +0.044 de PR-AUC frente a las columnas originales (gana en 80% de los pliegues) |
| Aporte del segmento como variable | Ninguno: sirve para la estrategia, no para predecir |
| Decisión | Contactar al 17% → capta 65% de las respuestas; tasa de respuesta de contactados 58% (vs 15%) |
| Ganancia por 1,000 clientes | Todos: −1,318 · regla: +15 · solo segmento Premium: +104 · **modelo: +578** |
| Qué predice la respuesta | Compra reciente, antigüedad, campañas aceptadas antes y comprar por catálogo en vez de tienda |
| Robustez | Sin recencia: AUC 0.86 · clientes más nuevos: AUC 0.96 · AUC entre 0.87 y 0.94 en cada segmento |

![Segmentos](reports/figuras/segmentos.png)

| Segmento | Clientes | Gasto | Respuesta | Qué hacer |
| --- | --- | --- | --- | --- |
| Premium por catálogo | 31% | 62% | 23% | Cuidarlos con ofertas de valor, no con descuentos |
| Familias del vino | 30% | 33% | 15% | Venta cruzada hacia carne y pescado, campañas digitales |
| Familias que cuidan el presupuesto | 22% | 2% | 7% | No contactar con esta oferta; promociones en tienda |
| Jóvenes de bajo gasto | 18% | 3% | 11% | Ofertas de entrada para desarrollarlos |

![Qué empuja la respuesta (SHAP)](reports/figuras/shap_resumen.png)

## Decisiones que vale la pena destacar

- **Quité duplicados antes de separar** entrenamiento y prueba, para que un mismo cliente no esté en ambos.
- **Validación cruzada anidada** para comparar algoritmos sin resultados optimistas, y un **conjunto de prueba intacto** hasta el final.
- **PR-AUC como métrica principal**: con 15% de positivos y una decisión que contacta solo a los primeros, importa la precisión arriba del ranking.
- **Preprocesamiento y segmentación dentro del pipeline**, ajustados solo con cada pliegue de entrenamiento.
- **Calibré las probabilidades** porque el umbral de decisión (27%) es una probabilidad.
- **No cambié de modelo después de ver la prueba**, aunque la logística salió algo mejor: la diferencia no es significativa y elegir con la prueba sería sobreajustar.
- **La métrica final es ganancia**, no AUC, con sensibilidad a los supuestos.

## Limitaciones

El modelo predice quién **acepta** la oferta, no quién compra **gracias** a ella: el siguiente paso es una campaña con grupo de control y un modelo de uplift. Es una sola campaña con 2,058 clientes únicos y la prueba tiene 63 respuestas. No se sabe si la recencia se midió antes de la campaña (por eso pruebo el modelo sin ella). Costo e ingreso son supuestos del caso.

## Cómo correrlo

```
pip install -r requirements.txt
python src/descargar_datos.py
jupyter notebook notebooks/propension_campana_segmentos.ipynb
```

El notebook corre de principio a fin en unos 5 minutos (la validación cruzada anidada es la parte más lenta).

## Estructura

```
├── data/
│   ├── raw/                          # datos descargados (no se suben)
│   └── processed/lista_campana.csv   # probabilidad y decisión por cliente
├── docs/documentacion_analisis.md
├── notebooks/propension_campana_segmentos.ipynb
├── reports/
│   ├── propension_campana_segmentos.html
│   └── figuras/
├── src/descargar_datos.py
├── preguntas_entrevista.md
└── requirements.txt
```
