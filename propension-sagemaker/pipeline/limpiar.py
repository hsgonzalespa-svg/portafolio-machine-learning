"""Borra lo que cobra mientras existe: monitoreo, endpoint y su configuración.

    python pipeline/limpiar.py            # monitoreo + endpoint
    python pipeline/limpiar.py --todo     # además el pipeline y el grupo del Model Registry
Los archivos en S3 no se borran: revísalos y bórralos desde la consola si ya no los usas.
"""
import argparse

import boto3
from botocore.exceptions import ClientError

import config

parser = argparse.ArgumentParser()
parser.add_argument("--todo", action="store_true")
args = parser.parse_args()
sm = boto3.client("sagemaker")


def intentar(descripcion, funcion, **kwargs):
    try:
        funcion(**kwargs)
        print(f"borrado: {descripcion}")
    except ClientError as e:
        print(f"no se borró {descripcion}: {e.response['Error']['Message']}")


intentar("monitoreo", sm.delete_monitoring_schedule, MonitoringScheduleName=config.MONITOREO)
intentar("endpoint", sm.delete_endpoint, EndpointName=config.ENDPOINT)
intentar("configuración del endpoint", sm.delete_endpoint_config, EndpointConfigName=config.ENDPOINT)
if args.todo:
    intentar("pipeline", sm.delete_pipeline, PipelineName=config.PIPELINE)
    for paquete in sm.list_model_packages(ModelPackageGroupName=config.GRUPO_MODELOS)["ModelPackageSummaryList"]:
        intentar(paquete["ModelPackageArn"], sm.delete_model_package, ModelPackageName=paquete["ModelPackageArn"])
    intentar("grupo del Model Registry", sm.delete_model_package_group, ModelPackageGroupName=config.GRUPO_MODELOS)
