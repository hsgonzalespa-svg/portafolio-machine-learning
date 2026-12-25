"""Pipeline de SageMaker: preparar → entrenar → evaluar → registrar si pasa el umbral.

Uso:
    python pipeline/pipeline.py --ver        # imprime la definición JSON, no crea nada
    python pipeline/pipeline.py --crear      # sube datos, crea o actualiza el pipeline y lo ejecuta

El modelo queda en el Model Registry con estado PendingManualApproval: una persona lo
revisa y lo aprueba antes de desplegarlo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

import config

RAIZ = Path(__file__).resolve().parents[1]
SRC = str(RAIZ / "src")


def construir_pipeline(sesion: PipelineSession, rol: str, bucket: str) -> Pipeline:
    datos_s3 = ParameterString("DatosEntrada", default_value=f"s3://{bucket}/{config.PREFIJO}/raw")
    tipo_proceso = ParameterString("TipoInstanciaProceso", default_value="ml.t3.medium")
    tipo_entrenamiento = ParameterString("TipoInstanciaEntrenamiento", default_value="ml.m5.large")
    auc_minimo = ParameterFloat("AucMinimo", default_value=0.85)
    estado_aprobacion = ParameterString("EstadoAprobacion", default_value="PendingManualApproval")

    procesador = SKLearnProcessor(
        framework_version=config.VERSION_SKLEARN,
        role=rol,
        instance_type=tipo_proceso,
        instance_count=1,
        base_job_name=f"{config.PREFIJO}-preparar",
        sagemaker_session=sesion,
    )

    # 1) Preparar datos
    paso_preparar = ProcessingStep(
        name="PrepararDatos",
        step_args=procesador.run(
            code=f"{SRC}/preparar_datos.py",
            inputs=[ProcessingInput(source=datos_s3, destination="/opt/ml/processing/input")],
            outputs=[
                ProcessingOutput(output_name=n, source=f"/opt/ml/processing/{n}")
                for n in ["train", "validation", "test", "scoring", "baseline"]
            ],
        ),
    )
    salida = paso_preparar.properties.ProcessingOutputConfig.Outputs

    # 2) Entrenar
    estimador = SKLearn(
        entry_point="entrenar.py",
        source_dir=SRC,
        framework_version=config.VERSION_SKLEARN,
        py_version="py3",
        role=rol,
        code_location=f"s3://{bucket}/{config.PREFIJO}/codigo",
        output_path=f"s3://{bucket}/{config.PREFIJO}/modelos",
        instance_type=tipo_entrenamiento,
        instance_count=1,
        base_job_name=f"{config.PREFIJO}-entrenar",
        hyperparameters={"learning-rate": 0.05, "max-iter": 300, "max-leaf-nodes": 15},
        metric_definitions=[
            {"Name": f"validation:{m}", "Regex": f"validation:{m}=([0-9\\.\\-]+)"}
            for m in ["auc", "pr_auc", "ganancia_por_mil", "pct_contactados"]
        ],
        sagemaker_session=sesion,
    )
    paso_entrenar = TrainingStep(
        name="Entrenar",
        step_args=estimador.fit({
            "train": TrainingInput(salida["train"].S3Output.S3Uri, content_type="text/csv"),
            "validation": TrainingInput(salida["validation"].S3Output.S3Uri, content_type="text/csv"),
        }),
    )
    artefacto = paso_entrenar.properties.ModelArtifacts.S3ModelArtifacts

    # 3) Evaluar en la prueba intacta
    evaluacion = PropertyFile(name="Evaluacion", output_name="evaluation", path="evaluation.json")
    paso_evaluar = ProcessingStep(
        name="Evaluar",
        step_args=procesador.run(
            code=f"{SRC}/evaluar.py",
            inputs=[
                ProcessingInput(source=artefacto, destination="/opt/ml/processing/model"),
                ProcessingInput(source=salida["test"].S3Output.S3Uri, destination="/opt/ml/processing/test"),
            ],
            outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
        ),
        property_files=[evaluacion],
    )

    # 4) Registrar en el Model Registry, con las métricas de prueba
    uri_evaluacion = Join(on="/", values=[
        paso_evaluar.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri,
        "evaluation.json",
    ])
    modelo = SKLearnModel(
        model_data=artefacto,
        role=rol,
        entry_point="entrenar.py",
        source_dir=SRC,
        framework_version=config.VERSION_SKLEARN,
        py_version="py3",
        code_location=f"s3://{bucket}/{config.PREFIJO}/codigo",
        sagemaker_session=sesion,
    )
    paso_registrar = ModelStep(
        name="Registrar",
        step_args=modelo.register(
            content_types=["text/csv"],
            response_types=["text/csv"],
            inference_instances=["ml.t2.medium", "ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=config.GRUPO_MODELOS,
            approval_status=estado_aprobacion,
            model_metrics=ModelMetrics(
                model_statistics=MetricsSource(s3_uri=uri_evaluacion, content_type="application/json")
            ),
        ),
    )

    # 5) Solo se registra si el AUC de prueba supera el mínimo
    auc_prueba = JsonGet(step_name=paso_evaluar.name, property_file=evaluacion,
                         json_path="binary_classification_metrics.auc.value")
    paso_condicion = ConditionStep(
        name="AucSuficiente",
        conditions=[ConditionGreaterThanOrEqualTo(left=auc_prueba, right=auc_minimo)],
        if_steps=[paso_registrar],
        else_steps=[FailStep(name="AucInsuficiente",
                             error_message=Join(on=" ", values=["AUC de prueba por debajo de", auc_minimo]))],
    )

    return Pipeline(
        name=config.PIPELINE,
        parameters=[datos_s3, tipo_proceso, tipo_entrenamiento, auc_minimo, estado_aprobacion],
        steps=[paso_preparar, paso_entrenar, paso_evaluar, paso_condicion],
        sagemaker_session=sesion,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--ver", action="store_true", help="imprime la definición, no crea nada")
    grupo.add_argument("--crear", action="store_true", help="crea o actualiza el pipeline y lo ejecuta")
    args = parser.parse_args()

    sesion = PipelineSession()
    rol = config.rol()
    bucket = config.bucket(sesion)
    pipeline = construir_pipeline(sesion, rol, bucket)

    if args.ver:
        print(json.dumps(json.loads(pipeline.definition()), indent=2))
        return

    destino = f"s3://{bucket}/{config.PREFIJO}/raw"
    sagemaker.s3.S3Uploader.upload(str(RAIZ / "data" / "raw" / "ifood_campana.csv"), destino, sagemaker_session=sesion)
    pipeline.upsert(role_arn=rol)
    ejecucion = pipeline.start()
    print(f"Pipeline en ejecución: {ejecucion.arn}")
    print("Sigue el avance en SageMaker Studio > Pipelines, o con: ejecucion.describe()")


if __name__ == "__main__":
    main()
