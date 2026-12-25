"""Corre los scripts como los corre SageMaker, pero en local, con datos reales."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PY = sys.executable


def test_preparar_entrenar_evaluar_e_inferir(tmp_path):
    datos = tmp_path / "procesado"
    subprocess.run([PY, RAIZ / "src" / "preparar_datos.py", "--entrada", RAIZ / "data" / "raw",
                    "--salida", datos], check=True)
    resumen = json.loads((datos / "resumen_preparacion.json").read_text())
    assert resumen["clientes_unicos"] < resumen["filas_originales"]  # se quitaron duplicados

    modelo = tmp_path / "modelo"
    entorno = {"SM_CHANNEL_TRAIN": str(datos / "train"), "SM_CHANNEL_VALIDATION": str(datos / "validation"),
               "SM_MODEL_DIR": str(modelo), "PATH": "/usr/bin:/bin"}
    salida = subprocess.run([PY, RAIZ / "src" / "entrenar.py"], env=entorno, check=True,
                            capture_output=True, text=True).stdout
    assert "validation:auc=" in salida
    assert (modelo / "model.joblib").exists()

    subprocess.run([PY, RAIZ / "src" / "evaluar.py", "--modelo", modelo, "--prueba", datos / "test",
                    "--salida", tmp_path / "eval"], check=True)
    evaluacion = json.loads((tmp_path / "eval" / "evaluation.json").read_text())
    assert evaluacion["binary_classification_metrics"]["auc"]["value"] > 0.8

    # Inferencia: mismas funciones que usa el endpoint
    import entrenar
    artefactos = entrenar.model_fn(str(modelo))
    filas = (datos / "scoring" / "base_clientes.csv").read_text().splitlines()[:5]
    probabilidades = entrenar.predict_fn(entrenar.input_fn("\n".join(filas).encode(), "text/csv"), artefactos)
    texto = entrenar.output_fn(probabilidades, "text/csv")
    assert len(texto.splitlines()) == 5
    assert all(0 <= float(v) <= 1 for v in texto.splitlines())
