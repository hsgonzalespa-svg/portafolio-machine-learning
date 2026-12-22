# Documentación del análisis: segmentación, propensión y decisión de campaña

## 1. Objetivo

Decidir a qué clientes contactar en la próxima campaña para que sea rentable, y describir a la base de clientes en segmentos que marketing pueda usar. La campaña piloto contactó a 2,240 clientes, costó 6,720 y trajo 3,674 en ingresos: perdió 3,046 unidades monetarias (UM).

## 2. Datos

| Aspecto | Detalle |
| --- | --- |
| Fuente | Caso público de iFood para su proceso de selección de analistas (repositorio `nailson/ifood-data-business-analyst-test` en GitHub; también circula en Kaggle como “Customer Personality Analysis”). El repositorio original no declara una licencia: lo uso con fines educativos y no redistribuyo los datos |
| Unidad | Un cliente |
| Original | 2,240 clientes, 29 columnas |
| Después de limpiar | 2,058 clientes únicos, tasa de respuesta 15.2% |
| Variable objetivo | `Response`: aceptó la oferta de la campaña piloto (1) o no (0) |
| Economía del caso | Costo 3 por contacto, ingreso 11 por respuesta → equilibrio en 27% de probabilidad |
| Particularidades | Montos de gasto acumulados en 2 años; no se indica la fecha exacta de medición de la recencia |

## 3. Calidad de datos

| Problema | Cuántos | Qué hice | Por qué |
| --- | --- | --- | --- |
| Filas idénticas salvo el ID | 182 | Quitar antes de separar entrenamiento y prueba | El mismo cliente en ambos conjuntos infla el desempeño |
| Año de nacimiento antes de 1920 | 3 | Convertir en faltante | Valores imposibles (1893, 1899, 1900) |
| Ingreso de 666,666 | 1 | Convertir en faltante | Valor de relleno |
| Ingreso faltante | 24 | Imputar con la mediana dentro del pipeline | La mediana se calcula solo con el pliegue de entrenamiento |
| Estado civil `YOLO`, `Absurd`, `Alone` | 7 | Agrupar como soltero | Categorías sin sentido o mínimas |
| Más compras con oferta que compras | 3 | Limitar la participación de ofertas a 100% | Inconsistencia de registro |
| Anomalías multivariadas (Isolation Forest) | 23 (1%) | No quitar | Son clientes reales y extremos (grandes compradores), no errores |

## 4. Decisiones de método

| Decisión | Alternativas | Por qué esta |
| --- | --- | --- |
| Variables de proporción (mix de categoría y canal, ofertas, ingreso por persona) | Solo montos originales | Describen el tipo de cliente y no solo su tamaño; la ablación mostró +0.044 de PR-AUC |
| Segmentar sin usar la respuesta a campañas | Incluir campañas aceptadas | Los segmentos deben describir al cliente, no la etiqueta |
| Logaritmo y estandarización antes de K-means | Sin transformar | K-means usa distancias; los montos son muy asimétricos |
| K-means con k = 4 | k = 2 (mejor silueta), k = 5 (mejor Davies-Bouldin), mezcla gaussiana, Ward | k = 2 solo separa gasto alto y bajo; k = 4 es el más estable de los k > 2 (ARI 0.94) e interpretable; con k ≥ 5 cae la estabilidad y empeoran silueta y Davies-Bouldin |
| Estabilidad con bootstrap y ARI | Solo métricas internas | Un segmento que cambia con cada muestra no sirve para negocio |
| Prueba de 20% separada al inicio | Solo validación cruzada | Una medición final que no influyó en ninguna decisión |
| Validación cruzada anidada (5 × 2 externo, 4 interno) | Validación cruzada simple con búsqueda | Elegir hiperparámetros y medir con los mismos pliegues da resultados optimistas |
| PR-AUC como métrica de selección | AUC, exactitud | Con 15% de positivos importa la precisión arriba del ranking; la exactitud no sirve (82% eligiendo siempre “no”) |
| Pipelines de scikit-learn | Preprocesar toda la base antes | Imputación, escalado y segmentación se ajustan solo con datos de entrenamiento de cada pliegue |
| LightGBM como modelo final | Logística, gradient boosting de sklearn | Mejor PR-AUC promedio y mejor Brier en validación anidada, con menos variación; las diferencias con los otros dos son pequeñas |
| Calibración sigmoide (Platt) | Sin calibrar, isotónica | LightGBM subestimaba (14.0% vs 15.2%); sigmoide corrige y la isotónica sobreajusta con pocos positivos |
| Umbral 3/11 = 27% | Umbral que maximiza ganancia en los datos | Sale de la economía de la campaña; optimizarlo en la prueba sería sobreajustar |
| SHAP + importancia por permutación | Solo importancia del modelo | La importancia de LightGBM por divisiones favorece variables continuas; dos métodos distintos que coinciden dan más confianza |

## 5. Validación

| Pieza | Diseño | Resultado |
| --- | --- | --- |
| Comparación de algoritmos | Validación anidada, 10 pliegues externos | LightGBM 0.903 AUC / 0.659 PR-AUC; gradient boosting 0.904 / 0.657; logística 0.900 / 0.654; random forest 0.883 / 0.609; regla 0.790 / 0.497 |
| Ablación | 15 pliegues pareados | Originales 0.653 → con variables creadas 0.697 → con segmento 0.692 (PR-AUC, LightGBM) |
| Calibración | Predicciones fuera de pliegue | Brier 0.078 sin calibrar → 0.077 con Platt |
| Prueba final | 412 clientes, 63 respuestas, bootstrap de 1,000 | AUC 0.914 (0.878 a 0.944), PR-AUC 0.694 (0.592 a 0.793) |
| Ganancia | Bootstrap de 2,000 | +578 por 1,000 clientes (342 a 833); 0% de remuestreos con pérdida |
| Sin recencia | 15 pliegues | AUC 0.859, PR-AUC 0.598 |
| Clientes nuevos | Entrena con el 80% más antiguo, prueba con el 20% más nuevo | AUC 0.964, PR-AUC 0.685 |
| Por segmento | Predicciones fuera de pliegue + prueba | AUC 0.87 a 0.94; probabilidad media igual a la tasa real en cada segmento |

## 6. Cómo leer los resultados

- **AUC 0.91:** si tomo un cliente que respondió y uno que no, el modelo le da más probabilidad al que respondió 91% de las veces.
- **PR-AUC 0.69:** la precisión promedio a lo largo del ranking; al azar sería 0.15.
- **Lift 4.5 en el 10% superior:** en el 10% de clientes con más probabilidad, la tasa de respuesta es 4.5 veces el promedio.
- **Ganancia por 1,000 clientes:** ganancia de la política en la prueba, llevada a una base de 1,000 clientes para comparar políticas.
- **Valor SHAP:** cuánto sube o baja cada variable la predicción de un cliente (en log-odds) frente a la predicción promedio.

## 7. Supuestos

- Costo de 3 por contacto e ingreso de 11 por respuesta, como define el caso. La tabla de sensibilidad muestra el resultado con costos de 2 a 5 e ingresos de 8 a 20.
- La próxima campaña se parece a la piloto (misma oferta, mismo tipo de cliente).
- Las variables están disponibles al momento de decidir a quién contactar.

## 8. Limitaciones y siguientes pasos

1. **Respuesta no es efecto incremental.** Algunos clientes habrían comprado igual. Siguiente paso: lanzar con un grupo de control al azar dentro de los seleccionados y entrenar un modelo de uplift.
2. **Tamaño:** 2,058 clientes y 63 respuestas en prueba; por eso reporto intervalos y no cambio de modelo por diferencias pequeñas.
3. **Recencia:** no se sabe si se midió antes de la campaña. Sin ella el modelo sigue siendo útil (AUC 0.86).
4. **Monitoreo en producción:** reentrenar después de cada campaña, revisar la calibración por segmento y vigilar la tasa de respuesta de los contactados con cartas de control (EWMA o CUSUM).
