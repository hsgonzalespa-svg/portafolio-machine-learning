# Arquitectura y decisiones

## Flujo

```
data/raw/ifood_campana.csv ──► S3 (raw)
                                 │
          SageMaker Pipelines    ▼
   ┌──────────────────────────────────────────────────────────────┐
   │ PrepararDatos (Processing, contenedor scikit-learn)          │
   │   limpia, quita duplicados, crea 23 variables, parte 64/16/20 │
   │        │ train / validation / test / scoring / baseline       │
   │        ▼                                                      │
   │ Entrenar (Training job, contenedor scikit-learn)              │
   │   gradient boosting + calibración; métricas a CloudWatch      │
   │        │ model.tar.gz                                         │
   │        ▼                                                      │
   │ Evaluar (Processing) ──► evaluation.json (AUC, PR-AUC, ganancia)│
   │        │                                                      │
   │        ▼                                                      │
   │ AucSuficiente: AUC de prueba ≥ AucMinimo?                      │
   │     sí ─► Registrar en Model Registry (PendingManualApproval) │
   │     no ─► Falla con mensaje                                    │
   └──────────────────────────────────────────────────────────────┘
                                 │  aprobación manual en Studio
                                 ▼
        ┌────────────────────────┴─────────────────────────┐
        ▼                                                  ▼
 Batch Transform (campaña mensual)            Endpoint en tiempo real
 puntúa toda la base y se apaga               + captura de datos
        │                                     + Model Monitor diario (drift)
        ▼
 armar_lista.py: contactar si p × 11 − 3 > 0
```

## Decisiones

| Decisión | Alternativa | Por qué esta |
| --- | --- | --- |
| Contenedor de scikit-learn administrado con `entrenar.py` propio | XGBoost integrado de SageMaker | Mantiene el mismo preprocesamiento (imputación, one-hot) dentro del modelo, así el endpoint recibe las variables tal cual; con XGBoost integrado habría que preprocesar aparte |
| Un solo archivo para entrenar e inferir (`model_fn`, `input_fn`, `predict_fn`, `output_fn`) | Archivo de inferencia separado | El orden de las variables viaja con el modelo (`variables.json`) y no se desalinea |
| Probabilidades calibradas | Puntaje sin calibrar | La regla de contacto usa la probabilidad (umbral 27%) |
| Condición de AUC antes de registrar | Registrar siempre | Un modelo peor no llega ni siquiera a revisión |
| Aprobación manual en el Model Registry | Aprobación automática | Una persona revisa métricas y datos antes de que el modelo se use |
| Batch Transform para la campaña | Endpoint siempre encendido | La campaña se arma una vez al mes: Batch Transform cobra solo mientras corre |
| Model Monitor con línea base del entrenamiento | Sin monitoreo | Detecta cambios en la distribución de las variables que llegan al endpoint |
| SDK de SageMaker v2 (`sagemaker<3`) | SDK v3 | Es la versión con más documentación y ejemplos para Pipelines y Model Monitor; AWS ya publicó la v3 y la v2 está en camino a dejar de usarse, así que migrar es el siguiente paso |

## Costos y cómo no pagar de más

- Se cobra por el tiempo de cada instancia: los jobs de procesamiento y entrenamiento cobran solo mientras corren; **un endpoint cobra todo el tiempo que exista**, aunque nadie lo use.
- Antes de empezar, crea una alerta de presupuesto en **AWS Budgets** (por ejemplo, de 5 dólares) y revisa en la página de precios de SageMaker qué cubre la capa gratuita para cuentas nuevas en tu región.
- Usa la ruta `--lote` para la campaña: no deja nada encendido.
- Si creaste el endpoint, al terminar corre `python pipeline/limpiar.py` y revisa en la consola (SageMaker > Inference > Endpoints) que no quede ninguno.
- El monitoreo programado también corre jobs: `limpiar.py` lo borra primero.
- Los archivos en S3 cobran poco, pero cobran: bórralos desde la consola si ya no los usas.
