"""Cómo se hizo: datos, método, calidad y descargas."""

from __future__ import annotations

import streamlit as st
import ui

import data

ui.setup("metodo")
meta = data.meta()

ui.hero("Detrás de escena", "Cómo se hizo",
        "De 15 archivos del CDC a una respuesta causal, en cinco fases y con cada decisión registrada.",
        estrellas=2)

fases = [
    ("1", "Inferencia clásica", "Auditoría de faltantes (test de Little, modelos MAR), contrastes de Welch y χ², "
     "ANOVA de Welch con post-hoc de Games-Howell."),
    ("2", "Gauss-Markov y PCA", "Modelo lineal de referencia, Breusch-Pagan, Jarque-Bera, distancia de Cook, VIF y "
     "PCA ajustado solo en Train."),
    ("3", "Torneo predictivo", "Logística regularizada, Naive Bayes, CART podado y Random Forest con validación "
     "cruzada estratificada, calibración y MDI vs. permutación."),
    ("4", "Inferencia causal", "DAG, criterio backdoor en DoWhy, IPW, refutaciones, Double ML y CATE en EconML."),
    ("5", "Producto", "Repositorio modular, 54 tests en GitHub Actions, bitácora de decisiones y esta app."),
]
cols = st.columns(5)
for col, (n, titulo, texto) in zip(cols, fases, strict=False):
    with col:
        st.markdown(f"""<div class="card"><div class="kpi" style="font-size:1.6rem">{n}</div>
        <h4>{titulo}</h4><p>{texto}</p></div>""", unsafe_allow_html=True)

st.markdown("&nbsp;")
izq, der = st.columns([1.4, 1], gap="large")
with izq:
    st.markdown("##### La cohorte")

    def miles(n: int) -> str:
        return f"{n:,}".replace(",", ".")

    st.markdown(
        f"""
- **Fuente:** NHANES 2017–marzo 2020 prepandemia (CDC), encuesta nacional con examen físico y laboratorio.
- **Población:** adultos de 50+ años examinados, **sin diabetes diagnosticada** ni medicación hipoglucemiante,
  con HbA1c plausible (≥ 4%). Excluir a los diagnosticados evita que la medicación y los cambios de hábito
  *por* el diagnóstico contaminen la comparación.
- **Muestra analítica:** {miles(meta['n'])} personas · Train {miles(meta['n_train'])} / Test {miles(meta['n_test'])}.
- **Tratamiento:** cumplir ≥ 150 min/semana de actividad moderada a vigorosa (la vigorosa cuenta doble).
- **Resultado:** HbA1c continua; para clasificar, HbA1c ≥ 5,7%.
""")
    st.markdown("##### Reglas que no se negociaron")
    st.markdown("- **Una sola partición** Train/Test, hecha antes de ajustar cualquier cosa.\n"
                "- **Sin fuga de datos:** imputación, escalado y PCA viven dentro de un Pipeline (hay tests que lo verifican).\n"
                "- **La app no reentrena:** muestra artefactos auditados que genera `python -m src.export_app`.")
with der:
    st.markdown("##### Limitaciones")
    st.markdown("- Diseño **transversal**: no descarta la causalidad inversa.\n"
                "- Actividad **autorreportada**, dominada por la actividad laboral.\n"
                "- Posibles confusores no medidos (dieta, genética).\n"
                "- La HbA1c puede leer distinto entre grupos étnicos.\n"
                "- Resultados para EE.UU. 2017–2020.")
    informe = data.ROOT / "informe" / "informe_tpi.pdf"
    if informe.exists():
        st.download_button("Descargar el informe (PDF)", informe.read_bytes(), "informe_tpi.pdf",
                           "application/pdf", icon=":material/picture_as_pdf:", use_container_width=True,
                           type="primary")
    st.link_button("Ver el repositorio en GitHub", "https://github.com/carojustcaro/tp-estadistica-avanzada",
                   icon=":material/code:", use_container_width=True)

st.markdown("&nbsp;")
st.caption("Carolina Uesato · Estadística Aplicada y Modelos de Regresión · Prof. Ivan Gonzalo Vilaboa · UCA 2026")
