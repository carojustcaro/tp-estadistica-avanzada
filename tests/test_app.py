"""Smoke tests de la web app: cada página se ejecuta sin errores y responde a la interacción."""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
ARTEFACTOS = ["cohorte_app.csv", "modelo_predictivo.joblib", "modelo_bootstrap.joblib", "pca.joblib",
              "cate_grid.csv", "app_meta.json", "causal_results.json", "torneo_test.csv"]
hay_artefactos = all((ROOT / "artifacts" / a).exists() for a in ARTEFACTOS)
pytestmark = pytest.mark.skipif(not hay_artefactos, reason="Faltan artefactos: python -m src.export_app")

PAGINAS = ["pages/inicio.py", "pages/diagnostico.py", "pages/predictivo.py", "pages/causal.py",
           "pages/metodo.py"]


def _app(pagina: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    if pagina != "pages/inicio.py":
        at.switch_page(pagina).run()
    return at


@pytest.mark.parametrize("pagina", PAGINAS)
def test_pagina_carga_sin_errores(pagina):
    at = _app(pagina)
    assert not at.exception, f"{pagina}: {at.exception}"


def test_simulador_responde_al_perfil_de_alto_riesgo():
    at = _app("pages/predictivo.py")
    bajo = next(b for b in at.button if "Bajo" in b.label)
    alto = next(b for b in at.button if "Alto" in b.label)
    bajo.click().run()
    edad_baja = at.session_state["p_edad"]
    alto.click().run()
    assert not at.exception
    assert at.session_state["p_edad"] > edad_baja
    assert at.session_state["p_cintura"] == 118


def test_dag_cambia_el_veredicto_al_ajustar_por_el_mediador():
    at = _app("pages/causal.py")
    html_antes = " ".join(m.value for m in at.markdown)
    assert "Criterio backdoor" in html_antes
    mediador = next(t for t in at.toggle if "mediador" in t.label)
    mediador.set_value(True).run()
    assert "Subestima el efecto total" in " ".join(m.value for m in at.markdown)
