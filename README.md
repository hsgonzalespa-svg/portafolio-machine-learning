# Portafolio de machine learning 

Proyectos de machine learning de punta a punta aplicados a decisiones comerciales y de riesgo de crédito: aprendizaje supervisado y no supervisado, feature engineering, validación rigurosa, explicabilidad y una decisión de negocio medida en dinero.

Cada proyecto trae su código y la documentación de sus decisiones (método, validación, supuestos y limitaciones); los de análisis traen además el notebook ejecutado y un reporte HTML.

## Proyectos

| Proyecto | Pregunta de negocio | Técnicas | Resultado |
| --- | --- | --- | --- |
| [¿A quién ofrecerle la próxima campaña?](./propension-campana-segmentos) | ¿A qué clientes contactar para que una campaña que perdía dinero sea rentable, y quiénes son esos clientes? | Isolation Forest, K-means / Ward / mezcla gaussiana con estabilidad bootstrap, regresión logística, random forest, gradient boosting y LightGBM con validación cruzada anidada, ablación de variables, calibración, SHAP | Contactando al 17% de la base se capta el 65% de las respuestas: de −1,318 a +578 por cada 1,000 clientes (AUC 0.91 en prueba) |
| [Impacto incremental de campañas (uplift)](./uplift-campanas) | ¿A quién le cambia la decisión una campaña, y cuánto se gana si solo alcanza para una parte de la base? | Experimento con grupo control, S-learner y T-learner, curvas Qini, valor de políticas sin sesgo, bootstrap | Con presupuesto para el 50%, el uplift logra el 84% del efecto (63% con un modelo de respuesta); el correo ganador deja +318 dólares por cada 1,000 clientes |
| [Scorecard de riesgo de crédito](./scorecard-riesgo-credito) | ¿A qué solicitantes aprobar, con un puntaje que riesgos pueda explicar, auditar y vigilar? | Binning monótono, WoE, IV, regresión logística, tabla de puntaje, Gini y KS, puntos de corte con sensibilidad, PSI, exportación a SQL | Gini 0.71 en prueba; con corte en 545 se aprueba el 88% y la mora de los aprobados baja de 6.7% a 3.2% |
| [Validación independiente de un modelo de riesgo de crédito](./validacion-modelo-riesgo) | ¿Se puede aprobar el uso de un scorecard de admisión, y qué hay que corregir antes? | Réplica completa en SQL (DuckDB), re-estimación propia, retador, Gini y KS fuera de tiempo, backtesting con prueba binomial y Hosmer-Lemeshow, PSI y CSI, marco SBS, SR 11-7 e IFRS 9 | Réplica con 100% de puntajes idénticos; detecta que en 2014 la PD espera 13.6% de default y se observa 18.9%; 6 recomendaciones por criticidad |
| [Detección de fraude con tarjeta](./deteccion-fraude) | ¿Qué transacciones revisar para detener más dinero robado, si cada alerta tiene un costo? | Clases muy desbalanceadas (0.17%), gradient boosting, PR-AUC, calibración, validación fuera de tiempo, umbral según costo, bootstrap pareado | La regla de pérdida esperada detiene el 65% del dinero con 148 alertas, frente a 60% con 179 del umbral de 0.5 |
| [El mismo modelo en AWS SageMaker, de punta a punta](./propension-sagemaker) | ¿Cómo se entrena, versiona, aprueba, usa y vigila el modelo en la nube? | SageMaker Pipelines, Processing, Training jobs, Model Registry con aprobación, Batch Transform, endpoint y Model Monitor | Código listo para correr en una cuenta de AWS; probado en local (AUC 0.89 en prueba). Aún sin ejecución en la nube |

## Cómo está construido cada proyecto

- **Datos públicos** que no se suben al repositorio; cada proyecto trae un script para descargarlos.
- **Sin fuga de información:** preprocesamiento dentro de pipelines de scikit-learn y un conjunto de prueba que no se toca hasta el final.
- **Resultados con incertidumbre:** intervalos bootstrap y comparaciones pareadas entre modelos.
- **Del modelo a la decisión:** la métrica final es la de negocio (ganancia, costo, alcance), con sensibilidad a los supuestos.

**Herramientas:** Python (pandas, NumPy, scikit-learn, LightGBM, SHAP, SciPy, Matplotlib) · AWS SageMaker · SQL · Power BI

**Inferencia causal:** experimentos con grupo control y modelos de uplift

**Riesgo de crédito:** scorecards (WoE, IV, regresión logística), Gini, KS, puntos de corte y monitoreo con PSI

**Validación de modelos:** réplica completa, backtesting, estabilidad e informe con recomendaciones, según la norma SBS de riesgo de modelo, SR 11-7 (hoy SR 26-2) e IFRS 9

**Fraude:** clasificación con clases muy desbalanceadas, PR-AUC, calibración y umbrales según costo

Más proyectos de analítica (experimentos, elasticidades, marketing mix, pronóstico y monitoreo) en mi [portafolio de data science](https://github.com/hsgonzalespa-svg/portafolio-data-science).
