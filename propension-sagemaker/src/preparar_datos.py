"""Limpieza, variables y partición de los datos.

Corre igual en local y como paso de procesamiento de SageMaker:
    python src/preparar_datos.py --entrada data/raw --salida data/processed
En SageMaker las rutas son /opt/ml/processing/input y /opt/ml/processing/<salida>.

Salidas (CSV con encabezado; la primera columna es la respuesta):
    train/train.csv, validation/validation.csv, test/test.csv
    scoring/base_clientes.csv   variables de toda la base, sin encabezado (para Batch Transform)
    scoring/ids.csv             ID de cada fila de base_clientes.csv, en el mismo orden
    baseline/baseline.csv       variables del entrenamiento con encabezado (línea base del monitoreo)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OBJETIVO = "respuesta"
SEMILLA = 42
CATEGORIAS = ["vino", "frutas", "carne", "pescado", "dulces", "oro"]


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["Z_CostContact", "Z_Revenue"])
    # El mismo cliente aparece con dos ID: se deja una sola fila por cliente,
    # antes de separar, para que no quede en entrenamiento y prueba a la vez.
    columnas_cliente = [c for c in df.columns if c != "ID"]
    df = df.drop_duplicates(subset=columnas_cliente, keep="first")
    df = df[df["Year_Birth"] >= 1920]                      # años de nacimiento imposibles
    df.loc[df["Income"] >= 600_000, "Income"] = np.nan     # ingreso de relleno (666,666)
    return df


def crear_variables(df: pd.DataFrame) -> pd.DataFrame:
    fecha_ref = pd.Timestamp("2014-10-04")  # un día después del último alta de la base
    gasto = df[["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]]
    gasto.columns = CATEGORIAS
    compras = df[["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]]
    total_compras = compras.sum(axis=1).replace(0, np.nan)
    gasto_total = gasto.sum(axis=1)

    x = pd.DataFrame({
        "ID": df["ID"],
        OBJETIVO: df["Response"].astype(int),
        "edad": 2014 - df["Year_Birth"],
        "ingreso": df["Income"],
        "hijos": df["Kidhome"] + df["Teenhome"],
        "antiguedad_dias": (fecha_ref - pd.to_datetime(df["Dt_Customer"])).dt.days,
        "recencia": df["Recency"],
        "gasto_total": gasto_total,
        "compras_total": total_compras.fillna(0),
        "ticket_promedio": gasto_total / total_compras,
        "compras_oferta_pct": df["NumDealsPurchases"] / total_compras,
        "visitas_web_mes": df["NumWebVisitsMonth"],
        "campanas_aceptadas": df[[f"AcceptedCmp{i}" for i in range(1, 6)]].sum(axis=1),
        "reclamo": df["Complain"],
        "educacion": df["Education"].replace({"2n Cycle": "Master"}),
        "pareja": df["Marital_Status"].isin(["Married", "Together"]).astype(int),
    })
    for c in CATEGORIAS:
        x[f"pct_{c}"] = gasto[c] / gasto_total.replace(0, np.nan)
    for c, nombre in zip(compras.columns, ["web", "catalogo", "tienda"]):
        x[f"pct_{nombre}"] = compras[c] / total_compras
    return x


def particionar(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Prueba 20% intacta; del resto, 20% para validación. Estratificado por la respuesta."""
    rng = np.random.default_rng(SEMILLA)
    partes = {"train": [], "validation": [], "test": []}
    for _, grupo in x.groupby(OBJETIVO):
        idx = rng.permutation(grupo.index.to_numpy())
        n_test = round(len(idx) * 0.20)
        n_val = round((len(idx) - n_test) * 0.20)
        partes["test"].append(grupo.loc[idx[:n_test]])
        partes["validation"].append(grupo.loc[idx[n_test:n_test + n_val]])
        partes["train"].append(grupo.loc[idx[n_test + n_val:]])
    return {k: pd.concat(v).sample(frac=1, random_state=SEMILLA) for k, v in partes.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrada", default="/opt/ml/processing/input")
    parser.add_argument("--salida", default="/opt/ml/processing")
    args = parser.parse_args()
    entrada, salida = Path(args.entrada), Path(args.salida)

    crudo = pd.read_csv(entrada / "ifood_campana.csv")
    x = crear_variables(limpiar(crudo))
    variables = [c for c in x.columns if c not in ("ID", OBJETIVO)]
    partes = particionar(x)

    for nombre, df in partes.items():
        (salida / nombre).mkdir(parents=True, exist_ok=True)
        df[[OBJETIVO] + variables].to_csv(salida / nombre / f"{nombre}.csv", index=False)

    (salida / "scoring").mkdir(parents=True, exist_ok=True)
    x[variables].to_csv(salida / "scoring" / "base_clientes.csv", index=False, header=False)
    x[["ID"]].to_csv(salida / "scoring" / "ids.csv", index=False)

    (salida / "baseline").mkdir(parents=True, exist_ok=True)
    partes["train"][variables].to_csv(salida / "baseline" / "baseline.csv", index=False)

    resumen = {
        "filas_originales": len(crudo),
        "clientes_unicos": len(x),
        "variables": variables,
        **{f"filas_{k}": len(v) for k, v in partes.items()},
        "tasa_respuesta": round(float(x[OBJETIVO].mean()), 4),
    }
    (salida / "resumen_preparacion.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(json.dumps(resumen, ensure_ascii=False))


if __name__ == "__main__":
    main()
