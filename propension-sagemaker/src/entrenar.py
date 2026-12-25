"""Entrenamiento e inferencia del modelo de propensión.

Es el "entry point" del contenedor de scikit-learn de SageMaker:
- En un training job, SageMaker corre `python entrenar.py` con las rutas en variables
  de entorno (SM_CHANNEL_TRAIN, SM_CHANNEL_VALIDATION, SM_MODEL_DIR).
- En un endpoint o en Batch Transform, SageMaker importa este archivo y usa
  model_fn, input_fn, predict_fn y output_fn.

Las métricas se imprimen como "validation:auc=0.9012" para que SageMaker las capture
con las metric_definitions del estimador.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

OBJETIVO = "respuesta"
CATEGORICAS = ["educacion"]


def construir_modelo(numericas: list[str], args) -> Pipeline:
    preprocesamiento = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
    ])
    gbm = HistGradientBoostingClassifier(
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        l2_regularization=args.l2_regularization,
        random_state=42,
    )
    # La decisión usa un umbral de probabilidad (contactar si p × 11 − 3 > 0),
    # por eso se calibran las probabilidades con validación cruzada.
    calibrado = CalibratedClassifierCV(gbm, method="sigmoid", cv=5)
    return Pipeline([("prep", preprocesamiento), ("modelo", calibrado)])


def ganancia_por_mil(y: np.ndarray, p: np.ndarray, costo: float, ingreso: float) -> tuple[float, float]:
    contactar = p * ingreso - costo > 0
    ganancia = (y[contactar] * ingreso).sum() - contactar.sum() * costo
    return 1000 * ganancia / len(y), float(contactar.mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    # Hiperparámetros (SageMaker los pasa como argumentos)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--max-leaf-nodes", type=int, default=15)
    parser.add_argument("--min-samples-leaf", type=int, default=20)
    parser.add_argument("--l2-regularization", type=float, default=1.0)
    parser.add_argument("--costo-contacto", type=float, default=3.0)
    parser.add_argument("--ingreso-respuesta", type=float, default=11.0)
    # Rutas (SageMaker las define en variables de entorno)
    parser.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data/processed/train"))
    parser.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION", "data/processed/validation"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    args = parser.parse_args()

    train = pd.read_csv(Path(args.train) / "train.csv")
    val = pd.read_csv(Path(args.validation) / "validation.csv")
    variables = [c for c in train.columns if c != OBJETIVO]
    numericas = [c for c in variables if c not in CATEGORICAS]

    modelo = construir_modelo(numericas, args)
    modelo.fit(train[variables], train[OBJETIVO])

    p_val = modelo.predict_proba(val[variables])[:, 1]
    y_val = val[OBJETIVO].to_numpy()
    ganancia, contactados = ganancia_por_mil(y_val, p_val, args.costo_contacto, args.ingreso_respuesta)
    metricas = {
        "auc": round(float(roc_auc_score(y_val, p_val)), 4),
        "pr_auc": round(float(average_precision_score(y_val, p_val)), 4),
        "ganancia_por_mil": round(ganancia, 1),
        "pct_contactados": round(contactados, 4),
    }
    for nombre, valor in metricas.items():
        print(f"validation:{nombre}={valor}")

    destino = Path(args.model_dir)
    destino.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, destino / "model.joblib")
    (destino / "variables.json").write_text(json.dumps(variables))
    (destino / "metricas_validacion.json").write_text(json.dumps(metricas, indent=2))


# ---------- Inferencia (endpoint y Batch Transform) ----------

def model_fn(model_dir: str):
    modelo = joblib.load(Path(model_dir) / "model.joblib")
    variables = json.loads((Path(model_dir) / "variables.json").read_text())
    return {"modelo": modelo, "variables": variables}


def input_fn(request_body, content_type: str = "text/csv") -> pd.DataFrame:
    """Recibe filas CSV sin encabezado, con las variables en el orden de variables.json."""
    if content_type != "text/csv":
        raise ValueError(f"Tipo de contenido no soportado: {content_type}")
    texto = request_body.decode("utf-8") if isinstance(request_body, (bytes, bytearray)) else request_body
    return pd.read_csv(io.StringIO(texto), header=None)


def predict_fn(datos: pd.DataFrame, artefactos: dict) -> np.ndarray:
    variables = artefactos["variables"]
    if datos.shape[1] != len(variables):
        raise ValueError(f"Se esperaban {len(variables)} columnas y llegaron {datos.shape[1]}")
    datos.columns = variables
    return artefactos["modelo"].predict_proba(datos)[:, 1]


def output_fn(probabilidades: np.ndarray, accept: str = "text/csv") -> str:
    return "\n".join(f"{p:.6f}" for p in probabilidades)


if __name__ == "__main__":
    main()
