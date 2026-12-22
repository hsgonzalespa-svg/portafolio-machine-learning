# Portafolio de machine learning · Hillary Gonzales

Proyectos de machine learning de punta a punta aplicados a decisiones comerciales: aprendizaje supervisado y no supervisado, feature engineering, validación rigurosa, explicabilidad y una decisión de negocio medida en dinero.

Cada proyecto trae su notebook ejecutado, un reporte HTML, la documentación del análisis (decisiones de método, validación, supuestos y limitaciones) y preguntas de entrevista.

## Proyectos

| Proyecto | Pregunta de negocio | Técnicas | Resultado |
| --- | --- | --- | --- |
| [¿A quién ofrecerle la próxima campaña?](./propension-campana-segmentos) | ¿A qué clientes contactar para que una campaña que perdía dinero sea rentable, y quiénes son esos clientes? | Isolation Forest, K-means / Ward / mezcla gaussiana con estabilidad bootstrap, regresión logística, random forest, gradient boosting y LightGBM con validación cruzada anidada, ablación de variables, calibración, SHAP | Contactando al 17% de la base se capta el 65% de las respuestas: de −1,318 a +578 por cada 1,000 clientes (AUC 0.91 en prueba) |

## Cómo está construido cada proyecto

- **Datos públicos** que no se suben al repositorio; cada proyecto trae un script para descargarlos.
- **Sin fuga de información:** preprocesamiento dentro de pipelines de scikit-learn y un conjunto de prueba que no se toca hasta el final.
- **Resultados con incertidumbre:** intervalos bootstrap y comparaciones pareadas entre modelos.
- **Del modelo a la decisión:** la métrica final es la de negocio (ganancia, costo, alcance), con sensibilidad a los supuestos.

**Herramientas:** Python (pandas, NumPy, scikit-learn, LightGBM, SHAP, SciPy, Matplotlib) · SQL · Power BI

Más proyectos de analítica (experimentos, elasticidades, marketing mix, pronóstico y monitoreo) en mi [portafolio de data science](https://github.com/hsgonzalespa-svg/portafolio-data-science).
