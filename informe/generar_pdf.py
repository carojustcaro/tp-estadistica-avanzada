"""Genera el informe en PDF.

1. Extrae las figuras del notebook ejecutado (notebooks/TP_Integrador_Final.ipynb) a informe/figuras/.
2. Imprime informe/informe.html a informe/informe_tpi.pdf con Microsoft Edge en modo headless
   (las fórmulas se renderizan con KaTeX, por eso hace falta conexión a internet).

Uso (desde la raíz del repo):
    python informe/generar_pdf.py
"""

from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
INFORME = ROOT / "informe"
FIGURAS = INFORME / "figuras"
NOTEBOOK = ROOT / "notebooks" / "TP_Integrador_Final.ipynb"

# Orden de aparición de los gráficos en el notebook
NOMBRES = [
    "f0_descriptivos",
    "f1_faltantes", "f1_qq_hba1c", "f1_activos_educacion", "f1_hba1c_etnia",
    "f2_residuos", "f2_cook", "f2_pca_scree",
    "f3_poda_ccp", "f3_oob", "f3_roc", "f3_calibracion", "f3_mdi_permutacion",
    "f4_dag", "f4_propensity_balance", "f4_cate", "f4_forest",
]

EDGE = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def exportar_figuras() -> None:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    imagenes = [o["data"]["image/png"] for c in nb.cells if c.cell_type == "code"
                for o in c.get("outputs", []) if "data" in o and "image/png" in o["data"]]
    if len(imagenes) != len(NOMBRES):
        sys.exit(f"El notebook tiene {len(imagenes)} gráficos y se esperaban {len(NOMBRES)}: "
                 "revisar NOMBRES.")
    FIGURAS.mkdir(exist_ok=True)
    for nombre, b64 in zip(NOMBRES, imagenes, strict=False):
        (FIGURAS / f"{nombre}.png").write_bytes(base64.b64decode(b64))
    print(f"{len(imagenes)} figuras exportadas a {FIGURAS.relative_to(ROOT)}")


def imprimir_pdf() -> None:
    edge = next((p for p in EDGE if p.exists()), None)
    if edge is None:
        sys.exit("No se encontró Microsoft Edge.")
    salida = INFORME / "informe_tpi.pdf"
    subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=20000", f"--print-to-pdf={salida}",
                    (INFORME / "informe.html").as_uri()], check=True)
    print(f"PDF generado: {salida.relative_to(ROOT)} ({salida.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    exportar_figuras()
    imprimir_pdf()
