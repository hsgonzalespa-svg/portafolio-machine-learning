"""Une las probabilidades de Batch Transform con los ID y aplica la regla de contacto.

    python pipeline/armar_lista.py --predicciones base_clientes.csv.out
Contactar si p × ingreso − costo > 0 (por defecto ingreso 11 y costo 3, los del caso).
"""
import argparse
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--predicciones", required=True, help="archivo .out descargado de S3")
parser.add_argument("--costo", type=float, default=3.0)
parser.add_argument("--ingreso", type=float, default=11.0)
args = parser.parse_args()

ids = pd.read_csv(RAIZ / "data" / "processed" / "scoring" / "ids.csv")
p = pd.read_csv(args.predicciones, header=None, names=["probabilidad"])
lista = ids.assign(probabilidad=p["probabilidad"]).sort_values("probabilidad", ascending=False)
lista["contactar"] = (lista["probabilidad"] * args.ingreso - args.costo > 0).astype(int)
lista.to_csv(RAIZ / "data" / "processed" / "lista_campana.csv", index=False)
print(f"{lista['contactar'].sum()} de {len(lista)} clientes a contactar")
