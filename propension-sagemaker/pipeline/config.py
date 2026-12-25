"""Configuración común para los scripts de SageMaker.

Se lee de variables de entorno para no escribir datos de la cuenta en el código:
    export SM_ROLE_ARN=arn:aws:iam::<cuenta>:role/<rol-de-sagemaker>
    export SM_BUCKET=<bucket>            # opcional: por defecto el bucket por defecto de SageMaker
    export AWS_DEFAULT_REGION=us-east-1  # o la región que uses
"""
import os

PREFIJO = "propension-campana"
GRUPO_MODELOS = "propension-campana"
PIPELINE = "propension-campana-pipeline"
ENDPOINT = "propension-campana-endpoint"
MONITOREO = "propension-campana-monitoreo"
VERSION_SKLEARN = "1.2-1"  # contenedor de scikit-learn administrado por AWS


def rol() -> str:
    valor = os.environ.get("SM_ROLE_ARN")
    if not valor:
        raise SystemExit("Define SM_ROLE_ARN con el ARN del rol de ejecución de SageMaker.")
    return valor


def bucket(sesion) -> str:
    return os.environ.get("SM_BUCKET") or sesion.default_bucket()
