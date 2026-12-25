"""Usa la última versión APROBADA del Model Registry.

Dos formas, según el uso:
    python pipeline/desplegar.py --lote       # Batch Transform: puntúa toda la base y se apaga solo
    python pipeline/desplegar.py --endpoint   # endpoint en tiempo real con captura de datos y Model Monitor

Para una campaña mensual basta con --lote: no deja nada encendido. El endpoint cobra por
hora mientras exista; bórralo con pipeline/limpiar.py cuando termines.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import boto3
import sagemaker
from sagemaker import ModelPackage
from sagemaker.model_monitor import CronExpressionGenerator, DataCaptureConfig, DefaultModelMonitor
from sagemaker.model_monitor.dataset_format import DatasetFormat

import config

RAIZ = Path(__file__).resolve().parents[1]


def ultimo_modelo_aprobado(cliente) -> str:
    respuesta = cliente.list_model_packages(
        ModelPackageGroupName=config.GRUPO_MODELOS,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )["ModelPackageSummaryList"]
    if not respuesta:
        raise SystemExit("No hay versiones aprobadas. Apruébala en Studio > Models > Model registry.")
    return respuesta[0]["ModelPackageArn"]


def main() -> None:
    parser = argparse.ArgumentParser()
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--lote", action="store_true")
    grupo.add_argument("--endpoint", action="store_true")
    args = parser.parse_args()

    sesion = sagemaker.Session()
    rol, bucket = config.rol(), config.bucket(sesion)
    arn = ultimo_modelo_aprobado(boto3.client("sagemaker"))
    modelo = ModelPackage(role=rol, model_package_arn=arn, sagemaker_session=sesion)
    print(f"Modelo: {arn}")

    if args.lote:
        base = sagemaker.s3.S3Uploader.upload(
            str(RAIZ / "data" / "processed" / "scoring" / "base_clientes.csv"),
            f"s3://{bucket}/{config.PREFIJO}/scoring", sagemaker_session=sesion)
        transformador = modelo.transformer(
            instance_count=1, instance_type="ml.m5.large", strategy="MultiRecord",
            assemble_with="Line", accept="text/csv",
            output_path=f"s3://{bucket}/{config.PREFIJO}/predicciones")
        transformador.transform(data=base, content_type="text/csv", split_type="Line")
        transformador.wait()
        print(f"Probabilidades en {transformador.output_path}. Arma la lista con pipeline/armar_lista.py")
        return

    captura = f"s3://{bucket}/{config.PREFIJO}/captura"
    modelo.deploy(
        initial_instance_count=1,
        instance_type="ml.t2.medium",
        endpoint_name=config.ENDPOINT,
        data_capture_config=DataCaptureConfig(enable_capture=True, sampling_percentage=100,
                                              destination_s3_uri=captura),
    )
    # Línea base del monitoreo: estadísticas y reglas sugeridas a partir del entrenamiento
    monitor = DefaultModelMonitor(role=rol, instance_count=1, instance_type="ml.m5.large",
                                  volume_size_in_gb=10, max_runtime_in_seconds=1800,
                                  sagemaker_session=sesion)
    baseline = sagemaker.s3.S3Uploader.upload(
        str(RAIZ / "data" / "processed" / "baseline" / "baseline.csv"),
        f"s3://{bucket}/{config.PREFIJO}/baseline", sagemaker_session=sesion)
    monitor.suggest_baseline(
        baseline_dataset=baseline,
        dataset_format=DatasetFormat.csv(header=True),
        output_s3_uri=f"s3://{bucket}/{config.PREFIJO}/baseline/resultado",
        wait=True,
    )
    monitor.create_monitoring_schedule(
        monitor_schedule_name=config.MONITOREO,
        endpoint_input=config.ENDPOINT,
        output_s3_uri=f"s3://{bucket}/{config.PREFIJO}/monitoreo",
        statistics=monitor.baseline_statistics(),
        constraints=monitor.suggested_constraints(),
        schedule_cron_expression=CronExpressionGenerator.daily(),
    )
    print(f"Endpoint {config.ENDPOINT} listo, con monitoreo diario de drift.")
    print("Recuerda: cobra por hora mientras exista. Bórralo con: python pipeline/limpiar.py")


if __name__ == "__main__":
    main()
