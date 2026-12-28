"""Descarga el dataset público "Give Me Some Credit" (Kaggle, 2011).

Kaggle pide iniciar sesión para bajarlo, así que el script usa una copia pública en
GitHub y comprueba que sea idéntica al original con su huella SHA-256. Si prefieres
la fuente oficial, baja cs-training.csv y cs-test.csv desde
https://www.kaggle.com/c/GiveMeSomeCredit/data y ponlos en data/raw/.
"""
import hashlib
import urllib.request
from pathlib import Path

DESTINO = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://media.githubusercontent.com/media/AlexCrescentini/credit_risk_loan_automation/main/data/"
ARCHIVOS = {
    "cs-training.csv": "1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac",
    "cs-test.csv": "bab363a2a807218d32a51f5fc9668b8be7977795065edd386abc8546abaa5b78",
}


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)
    for nombre, huella in ARCHIVOS.items():
        ruta = DESTINO / nombre
        if not (ruta.exists() and sha256(ruta) == huella):
            print(f"Descargando {nombre}...")
            urllib.request.urlretrieve(BASE + nombre, ruta)
        if sha256(ruta) != huella:
            raise SystemExit(f"{nombre} no coincide con el archivo original; bórralo y vuelve a intentar.")
        print(f"{nombre} listo ({ruta.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
