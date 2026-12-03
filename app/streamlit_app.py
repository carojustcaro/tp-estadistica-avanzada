"""Web app del TPI · Actividad física y HbA1c en adultos de 50+ (NHANES 2017–2020).

Ejecutar desde la raíz del repo:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import ui  # noqa: E402

st.set_page_config(page_title="HbA1c · predecir vs. intervenir", page_icon="⭐", layout="wide",
                   initial_sidebar_state="expanded")
ui.setup("app")

paginas = [
    st.Page(APP / "pages" / "inicio.py", title="Inicio", icon=":material/auto_awesome:", default=True),
    st.Page(APP / "pages" / "diagnostico.py", title="Explorar los datos", icon=":material/scatter_plot:"),
    st.Page(APP / "pages" / "predictivo.py", title="Simulador de riesgo", icon=":material/monitor_heart:"),
    st.Page(APP / "pages" / "causal.py", title="¿Y si fuera activo?", icon=":material/alt_route:"),
    st.Page(APP / "pages" / "metodo.py", title="Cómo se hizo", icon=":material/menu_book:"),
]
nav = st.navigation(paginas)

with st.sidebar:
    st.markdown(f"<div style='display:flex;gap:6px;align-items:center;margin:4px 0 2px'>"
                f"{ui.estrella(26)}{ui.estrella(18, cara=False, rot=18)}</div>", unsafe_allow_html=True)
    st.markdown("**HbA1c · predecir vs. intervenir**")
    st.caption("TPI · Estadística Aplicada y Modelos de Regresión · UCA 2026 · Carolina Uesato")

nav.run()

with st.sidebar:
    st.divider()
    st.caption("Datos: NHANES 2017–mar 2020 (CDC). Herramienta educativa: **no reemplaza una consulta médica**.")
