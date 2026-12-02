"""Descarga de los archivos NHANES 2017–marzo 2020 (prepandemia) desde el CDC.

Uso:
    python -m src.data_download

Los .XPT quedan en data/raw/ (no se versionan en git: se regeneran con este script).
"""

from __future__ import annotations

from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Archivo -> para qué se usa en el TP
FILES: dict[str, str] = {
    "P_DEMO": "Demografía, ingreso (INDFMPIR), educación, pesos muestrales",
    "P_BMX": "Antropometría: peso, IMC, cintura (mediadores)",
    "P_BPXO": "Presión arterial oscilométrica",
    "P_GHB": "HbA1c (resultado Y)",
    "P_TCHOL": "Colesterol total",
    "P_HDL": "Colesterol HDL",
    "P_HSCRP": "Proteína C reactiva de alta sensibilidad",
    "P_PAQ": "Actividad física (tratamiento T)",
    "P_SLQ": "Sueño",
    "P_SMQ": "Tabaquismo",
    "P_ALQ": "Alcohol",
    "P_DIQ": "Diabetes diagnosticada / pruebas recientes (criterio de exclusión y colisionador)",
    "P_BPQ": "Hipertensión diagnosticada y medicación",
    "P_MCQ": "Condiciones médicas previas (ECV, cáncer)",
    "P_HIQ": "Cobertura de salud",
}

URL_PATTERNS = [
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.xpt",
    "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/{name}.XPT",
]


def _is_xpt(content: bytes) -> bool:
    return content[:6] == b"HEADER"


def download(name: str, force: bool = False) -> Path:
    dest = RAW_DIR / f"{name}.xpt"
    if dest.exists() and not force:
        return dest
    last_error = None
    for pattern in URL_PATTERNS:
        url = pattern.format(name=name)
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200 and _is_xpt(r.content):
                dest.write_bytes(r.content)
                return dest
            last_error = f"{url} -> HTTP {r.status_code}"
        except requests.RequestException as exc:  # pragma: no cover
            last_error = f"{url} -> {exc}"
    raise RuntimeError(f"No se pudo descargar {name}: {last_error}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, desc in FILES.items():
        try:
            path = download(name)
            print(f"{name:9s} {path.stat().st_size/1e6:6.2f} MB  {desc}")
        except RuntimeError as exc:
            missing.append(name)
            print(f"{name:9s}  NO DISPONIBLE ({exc})")
    if missing:
        print(f"\nArchivos no publicados para este ciclo: {missing}")


if __name__ == "__main__":
    main()
