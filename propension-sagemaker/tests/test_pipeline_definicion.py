"""Construye la definición del pipeline sin conectarse a AWS (las llamadas se simulan).

Comprueba que los pasos, la condición y el registro quedan bien conectados. No crea
ni ejecuta nada en AWS.
"""
import json
import os
from unittest import mock

import pytest


@pytest.fixture
def entorno_falso(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "falso")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "falso")
    monkeypatch.setenv("SAGEMAKER_SUPPRESS_V2_WARNING", "1")


def _api_falsa(self, operacion, kwargs):
    if operacion == "GetCallerIdentity":
        return {"Account": "123456789012", "Arn": "arn:aws:iam::123456789012:user/prueba", "UserId": "x"}
    if operacion == "ListBuckets":
        return {"Buckets": [{"Name": "bucket-de-prueba"}]}
    return {}


def test_definicion_del_pipeline(entorno_falso):
    with mock.patch("botocore.client.BaseClient._make_api_call", _api_falsa), \
         mock.patch("boto3.s3.inject.upload_file", lambda *a, **k: None), \
         mock.patch("boto3.s3.inject.object_upload_file", lambda *a, **k: None), \
         mock.patch("boto3.s3.inject.bucket_upload_file", lambda *a, **k: None):
        from sagemaker.workflow.pipeline_context import PipelineSession
        import pipeline as modulo

        sesion = PipelineSession(default_bucket="bucket-de-prueba")
        p = modulo.construir_pipeline(sesion, "arn:aws:iam::123456789012:role/SageMakerRole", "bucket-de-prueba")
        definicion = json.loads(p.definition())

    pasos = {s["Name"]: s for s in definicion["Steps"]}
    assert list(pasos) == ["PrepararDatos", "Entrenar", "Evaluar", "AucSuficiente"]
    assert pasos["Entrenar"]["Type"] == "Training"
    condicion = pasos["AucSuficiente"]["Arguments"]
    assert [s["Name"] for s in condicion["IfSteps"]][0].startswith("Registrar")
    assert condicion["ElseSteps"][0]["Name"] == "AucInsuficiente"
    nombres_parametros = {x["Name"] for x in definicion["Parameters"]}
    assert {"AucMinimo", "EstadoAprobacion", "DatosEntrada"} <= nombres_parametros
