"""Descarga el experimento de correo de Kevin Hillstrom (MineThatData, 2008).

El sitio original ya no responde, así que el script usa una copia pública en GitHub
y comprueba con su huella SHA-256 que el CSV sea el de 64,000 clientes.
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

DESTINO = Path(__file__).resolve().parents[1] / "data" / "raw" / "hillstrom.csv"
URL = "https://media.githubusercontent.com/media/jroessler/autoum/main/autoum/datasets/data/hillstrom.csv.zip"
HUELLA = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"


def main():
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    if not (DESTINO.exists() and hashlib.sha256(DESTINO.read_bytes()).hexdigest() == HUELLA):
        print("Descargando hillstrom.csv...")
        datos = urllib.request.urlopen(URL).read()
        DESTINO.write_bytes(zipfile.ZipFile(io.BytesIO(datos)).read("hillstrom.csv"))
    if hashlib.sha256(DESTINO.read_bytes()).hexdigest() != HUELLA:
        raise SystemExit("El archivo no coincide con el original; bórralo y vuelve a intentar.")
    print(f"hillstrom.csv listo ({DESTINO.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
