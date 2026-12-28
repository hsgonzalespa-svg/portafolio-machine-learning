"""Descarga el dataset público "Credit Card Fraud Detection" (Worldline y Machine Learning
Group de la ULB, licencia Open Database) desde una copia en GitHub y verifica su huella.

    python src/descargar_datos.py
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://media.githubusercontent.com/media/mattborghi/EngineML/master/"
       "10_OutlierAnalysis/Credit%20Card%20Fraud%20Detection/Data/creditcard.csv.zip")
SHA256_CSV = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
DESTINO = Path(__file__).resolve().parents[1] / "data/raw/creditcard.csv"


def huella(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    if DESTINO.exists() and huella(DESTINO.read_bytes()) == SHA256_CSV:
        print("Ya está descargado:", DESTINO)
        return
    print("Descargando (~69 MB)...")
    with urllib.request.urlopen(URL, timeout=600) as r:
        contenido = r.read()
    csv = zipfile.ZipFile(io.BytesIO(contenido)).read("creditcard.csv")
    if huella(csv) != SHA256_CSV:
        raise SystemExit("La huella del archivo no coincide; no se guarda.")
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    DESTINO.write_bytes(csv)
    print("Listo:", DESTINO)


if __name__ == "__main__":
    main()
