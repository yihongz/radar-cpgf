"""Baixa os extratos mensais do CPGF do Portal da Transparência.

Uso: python -m src.download 2024 2025
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://portaldatransparencia.gov.br/download-de-dados/cpgf/{ym}"
# o portal recusa requisições sem Referer
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://portaldatransparencia.gov.br/download-de-dados/historico/cpgf",
}


def baixar_mes(ano, mes, destino):
    ym = f"{ano}{mes:02d}"
    req = urllib.request.Request(URL.format(ym=ym), headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            dados = resp.read()
    except Exception as exc:
        print(f"{ym}: falhou ({exc})")
        return False
    if not dados.startswith(b"PK"):
        print(f"{ym}: sem arquivo disponível")
        return False
    zipfile.ZipFile(io.BytesIO(dados)).extractall(destino)
    print(f"{ym}: ok")
    return True


def main():
    anos = [int(a) for a in sys.argv[1:]] or [2024, 2025]
    destino = Path("data/raw")
    destino.mkdir(parents=True, exist_ok=True)
    for ano in range(min(anos), max(anos) + 1):
        for mes in range(1, 13):
            baixar_mes(ano, mes, destino)


if __name__ == "__main__":
    main()
