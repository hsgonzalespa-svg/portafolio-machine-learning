# Modelo de propensión en AWS SageMaker: de punta a punta

**Qué es:** llevé mi [modelo de propensión para campañas](../propension-campana-segmentos) a **AWS SageMaker** como se haría en producción: un **pipeline de SageMaker** que prepara los datos, entrena en un training job, evalúa en datos que el modelo no vio y **registra el modelo en el Model Registry solo si supera un AUC mínimo**. Después, la versión aprobada se usa con **Batch Transform** para puntuar a toda la base de clientes, o en un **endpoint** con **Model Monitor** para detectar drift.

> **Estado:** el código está listo para correr en una cuenta de AWS. Todavía no lo ejecuté en la nube, así que aquí no hay métricas ni capturas de SageMaker. Lo que sí está probado: los scripts corren de principio a fin en local, igual que dentro de los contenedores de SageMaker, y la definición del pipeline se construye sin errores (con las llamadas a AWS simuladas en las pruebas).

## El problema de negocio

Un equipo de CRM necesita decidir **a quién contactar en una campaña** con presupuesto limitado. La campaña piloto contactó a todos y perdió dinero. El modelo estima la probabilidad de que cada cliente responda y se contacta solo si `probabilidad × 11 − 3 > 0` (ingreso por respuesta y costo por contacto del caso). Este proyecto resuelve la parte que viene después del notebook: **entrenar, versionar, aprobar, usar y vigilar el modelo** en la nube.

## Datos

Caso público de **iFood**: 2,240 filas de clientes de una cadena de alimentos con gasto por categoría, compras por canal, respuesta a campañas anteriores y `Response` (respuesta a la campaña piloto). Antes de partir los datos quito 182 clientes duplicados (el mismo cliente con dos ID) y 3 con años de nacimiento imposibles; quedan 2,055. Los datos no se suben al repositorio: `src/descargar_datos.py` los descarga.

## Qué hay en el proyecto

| Pieza | Servicio de AWS | Archivo |
| --- | --- | --- |
| Limpieza, 23 variables y partición 64/16/20 estratificada | SageMaker Processing (contenedor de scikit-learn) | `src/preparar_datos.py` |
| Entrenamiento: gradient boosting con probabilidades calibradas; métricas capturadas con expresiones regulares | SageMaker Training job | `src/entrenar.py` |
| Inferencia: `model_fn`, `input_fn`, `predict_fn`, `output_fn` (CSV sin encabezado) | Endpoint y Batch Transform | `src/entrenar.py` |
| Evaluación en la prueba intacta: AUC, PR-AUC, ganancia por cada 1,000 clientes y lift | SageMaker Processing | `src/evaluar.py` |
| Orquestación con parámetros, condición de AUC mínimo y registro con métricas | SageMaker Pipelines y Model Registry | `pipeline/pipeline.py` |
| Puntuación mensual de toda la base | Batch Transform | `pipeline/desplegar.py --lote` |
| Endpoint con captura de datos, línea base y monitoreo diario de drift | Endpoints y Model Monitor | `pipeline/desplegar.py --endpoint` |
| Lista de campaña con la regla de contacto | Local | `pipeline/armar_lista.py` |
| Borrar lo que cobra (monitoreo, endpoint) | | `pipeline/limpiar.py` |
| Pruebas locales y de la definición del pipeline | | `tests/` |

El diagrama del flujo, las decisiones y los costos están en [docs/arquitectura.md](docs/arquitectura.md).

## Resultados de la corrida local

Son los mismos scripts que corre SageMaker, ejecutados en local con las mismas variables de entorno. En la nube deberían dar lo mismo, porque la partición usa una semilla fija.

| Métrica | Validación | Prueba (20% intacto) |
| --- | --- | --- |
| AUC | 0.913 | 0.894 |
| PR-AUC | 0.674 | 0.645 |
| Clientes a contactar | 16% | 18% |
| Respuestas captadas | | 67% |
| Ganancia por cada 1,000 clientes | +611 | +584 (contactar a todos: −1,314) |
| Lift del 10% con mayor probabilidad | | 4.6 veces el promedio |

## Cómo correrlo

### 1. En local (gratis)

```
pip install -r requirements.txt
python src/descargar_datos.py
python src/preparar_datos.py --entrada data/raw --salida data/processed
python src/entrenar.py
python src/evaluar.py --modelo model --prueba data/processed/test --salida reports
pytest tests
```

Esta parte también corre en **SageMaker Studio Lab**, que es gratis, pero Studio Lab no viene conectado a una cuenta de AWS: para el pipeline hace falta una cuenta.

### 2. En tu cuenta de AWS

Necesitas una cuenta de AWS, un rol de ejecución de SageMaker (con acceso a S3) y credenciales configuradas (`aws configure`), o correrlo desde un notebook de SageMaker Studio.

```
export AWS_DEFAULT_REGION=us-east-1
export SM_ROLE_ARN=arn:aws:iam::<tu-cuenta>:role/<tu-rol-de-sagemaker>

python pipeline/pipeline.py --ver      # revisa la definición, no crea nada
python pipeline/pipeline.py --crear    # sube los datos a S3, crea el pipeline y lo ejecuta
```

Cuando termine, revisa las métricas en **SageMaker Studio > Models > Model registry > propension-campana** y aprueba la versión. Luego:

```
python pipeline/desplegar.py --lote                                   # puntúa toda la base
aws s3 cp s3://<bucket>/propension-campana/predicciones/base_clientes.csv.out .
python pipeline/armar_lista.py --predicciones base_clientes.csv.out
```

### Costos: antes de empezar

- Crea una **alerta en AWS Budgets** y revisa en la página de precios de SageMaker qué cubre la capa gratuita en tu región.
- El pipeline usa instancias pequeñas (`ml.t3.medium` para procesar y `ml.m5.large` para entrenar), que cobran solo mientras corren.
- `--lote` no deja nada encendido. **El endpoint (`--endpoint`) cobra cada hora que exista**, aunque nadie lo use.
- Al terminar: `python pipeline/limpiar.py` borra el monitoreo, el endpoint y su configuración. Revisa en la consola que no quede ningún endpoint.

## Limitaciones

- No está ejecutado en AWS todavía: los nombres de instancia, la versión del contenedor de scikit-learn (`1.2-1`) y los permisos del rol pueden necesitar ajustes según la cuenta y la región.
- Usa el SDK de SageMaker v2; AWS ya publicó la v3 y la v2 está en camino a dejar de usarse.
- El modelo predice quién acepta la oferta, no quién compra gracias a ella (para eso hace falta un grupo de control y un modelo de uplift).
- Con 2,055 clientes, SageMaker es más de lo que el modelo necesita: el valor está en mostrar el flujo que se usa con bases grandes.

## Estructura

```
├── src/
│   ├── descargar_datos.py
│   ├── preparar_datos.py      # paso de procesamiento
│   ├── entrenar.py            # entrenamiento e inferencia
│   └── evaluar.py             # paso de evaluación
├── pipeline/
│   ├── config.py              # nombres y variables de entorno
│   ├── pipeline.py            # SageMaker Pipelines + Model Registry
│   ├── desplegar.py           # Batch Transform o endpoint + Model Monitor
│   ├── armar_lista.py
│   └── limpiar.py
├── tests/
├── docs/arquitectura.md
└── requirements.txt
```
