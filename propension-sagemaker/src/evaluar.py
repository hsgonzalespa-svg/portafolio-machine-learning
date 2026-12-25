"""Evalúa el modelo entrenado en el 20% de prueba que no se tocó.

Corre como paso de procesamiento en SageMaker Pipelines (o en local):
    python src/evaluar.py --modelo model --prueba data/processed/test --salida reports
Escribe evaluation.json con el formato que lee el Model Registry
(binary_classification_metrics) y las métricas de negocio.
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

OBJETIVO = "respuesta"


def cargar_modelo(carpeta: Path):
    tar = carpeta / "model.tar.gz"
    if tar.exists():  # así llega el artefacto del training job
        with tarfile.open(tar) as t:
            t.extractall(carpeta)
    return joblib.load(carpeta / "model.joblib"), json.loads((carpeta / "variables.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="/opt/ml/processing/model")
    parser.add_argument("--prueba", default="/opt/ml/processing/test")
    parser.add_argument("--salida", default="/opt/ml/processing/evaluation")
    parser.add_argument("--costo-contacto", type=float, default=3.0)
    parser.add_argument("--ingreso-respuesta", type=float, default=11.0)
    args = parser.parse_args()

    modelo, variables = cargar_modelo(Path(args.modelo))
    prueba = pd.read_csv(Path(args.prueba) / "test.csv")
    y = prueba[OBJETIVO].to_numpy()
    p = modelo.predict_proba(prueba[variables])[:, 1]

    contactar = p * args.ingreso_respuesta - args.costo_contacto > 0
    ganancia = (y[contactar] * args.ingreso_respuesta).sum() - contactar.sum() * args.costo_contacto
    ganancia_todos = y.sum() * args.ingreso_respuesta - len(y) * args.costo_contacto
    top10 = np.argsort(-p)[: max(1, len(p) // 10)]

    resultado = {
        "binary_classification_metrics": {
            "auc": {"value": round(float(roc_auc_score(y, p)), 4), "standard_deviation": "NaN"},
            "pr_auc": {"value": round(float(average_precision_score(y, p)), 4), "standard_deviation": "NaN"},
        },
        "negocio": {
            "clientes_prueba": int(len(y)),
            "pct_contactados": round(float(contactar.mean()), 4),
            "pct_respuestas_captadas": round(float(y[contactar].sum() / y.sum()), 4),
            "ganancia_por_mil_modelo": round(float(1000 * ganancia / len(y)), 1),
            "ganancia_por_mil_contactar_a_todos": round(float(1000 * ganancia_todos / len(y)), 1),
            "lift_top10": round(float(y[top10].mean() / y.mean()), 2),
        },
    }
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "evaluation.json").write_text(json.dumps(resultado, indent=2))
    print(json.dumps(resultado, indent=2))


if __name__ == "__main__":
    main()
