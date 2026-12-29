"""Descarga la base pública de préstamos de Lending Club (versión de 396,030 créditos terminados)
desde una copia en GitHub y verifica su huella.

    python src/descargar_datos.py
"""
import hashlib
import urllib.request
from pathlib import Path

URL = ("https://media.githubusercontent.com/media/Bug-Finderr/loan-prediction-nn/main/"
       "data/lending_club_loan_two.csv")
SHA256 = "7e63af47a810b1f5d8304108d606a4788c671efc992d23c05751611a7d4c1fda"
DESTINO = Path(__file__).resolve().parents[1] / "data/raw/lending_club_loan_two.csv"


def main():
    if DESTINO.exists() and hashlib.sha256(DESTINO.read_bytes()).hexdigest() == SHA256:
        print("Ya está descargado:", DESTINO)
        return
    print("Descargando (~100 MB)...")
    with urllib.request.urlopen(URL, timeout=900) as r:
        contenido = r.read()
    if hashlib.sha256(contenido).hexdigest() != SHA256:
        raise SystemExit("La huella del archivo no coincide; no se guarda.")
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    DESTINO.write_bytes(contenido)
    print("Listo:", DESTINO)


if __name__ == "__main__":
    main()
