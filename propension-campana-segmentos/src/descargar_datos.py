"""Descarga los datos del caso iFood (campaña de marketing) a data/raw/.

Corre, desde la carpeta del proyecto:
    python src/descargar_datos.py

Fuente: caso público de iFood para su proceso de selección de analistas de datos,
publicado en GitHub (nailson/ifood-data-business-analyst-test). También circula en
Kaggle como "Customer Personality Analysis".
"""
from pathlib import Path
from urllib.request import urlretrieve

URL = ("https://raw.githubusercontent.com/nailson/ifood-data-business-analyst-test/"
       "master/ml_project1_data.csv")
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
destino = RAW / "ifood_campana.csv"
urlretrieve(URL, destino)
print(f"Listo: {destino} ({destino.stat().st_size / 1024:.0f} KB)")
