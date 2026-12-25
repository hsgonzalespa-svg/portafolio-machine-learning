"""Descarga los datos del caso iFood (campaña de marketing) a data/raw/.

Fuente: caso público de iFood para su proceso de selección de analistas de datos,
publicado en GitHub (nailson/ifood-data-business-analyst-test).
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
