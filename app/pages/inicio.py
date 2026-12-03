"""Página de inicio: la historia en 30 segundos."""

from __future__ import annotations

import streamlit as st
import ui

import data

ui.setup("inicio")
meta, causal = data.meta(), data.causal()
ate = causal["ate"]

ui.hero(
    "Trabajo Práctico Integrador · NHANES 2017–2020",
    "Predecir no es intervenir",
    "¿Quién tiene prediabetes? ¿Y si esa persona empezara a moverse más, bajaría su HbA1c? "
    "Dos preguntas que parecen la misma y se responden con herramientas distintas.",
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    ui.kpi("Personas analizadas", f"{meta['n']:,}".replace(",", "."), "50+ años, sin diagnóstico de diabetes")
with c2:
    ui.kpi("Con prediabetes o más", ui.pct(meta["tasa_base"]), "HbA1c ≥ 5,7% · casi 1 de cada 2")
with c3:
    ui.kpi("Mejor modelo predictivo", f"AUC {ui.fmt(meta['auc_test'], 2)}",
           "Logística Lasso · bien calibrada")
with c4:
    reg = ate["Regresión backdoor"]["ate"]
    ui.kpi("Efecto causal de ser activo", f"{ui.fmt(reg, 3, signo=True)}",
           "puntos de HbA1c · IC incluye el 0")

st.markdown("&nbsp;")
st.subheader("¿Qué es la HbA1c?")
col_a, col_b = st.columns([3, 2])
with col_a:
    st.markdown(
        "Es un análisis de sangre que mide qué porcentaje de la **hemoglobina** (la proteína de los "
        "glóbulos rojos que transporta oxígeno) tiene glucosa adherida. Como los glóbulos rojos viven "
        "unos tres meses, refleja el **promedio de glucosa de los últimos 2 o 3 meses**, no solo el de "
        "un día. No requiere ayuno.")
with col_b:
    st.markdown(
        """<div class="card">
        <div class="kpi-label">Cómo se interpreta</div>
        <p style="margin-top:6px"><span class="chip ok">&lt; 5,7%</span> por debajo del umbral<br>
        <span class="chip warn">5,7–6,4%</span> rango de prediabetes<br>
        <span class="chip bad">≥ 6,5%</span> compatible con diabetes</p></div>""",
        unsafe_allow_html=True)

st.markdown("&nbsp;")
st.subheader("Recorré la app")
a, b, c = st.columns(3)
with a:
    ui.card("Explorar los datos", "Filtrá la muestra, mirá las distribuciones y ubicá a cada persona en el "
            "mapa de componentes principales.", "🔭")
    st.page_link("pages/diagnostico.py", label="Ir a explorar", icon=":material/arrow_forward:")
with b:
    ui.card("Simulador de riesgo", "Armá un perfil y mirá la probabilidad de prediabetes que estima el modelo, "
            "con su incertidumbre y qué la empuja hacia arriba o abajo.", "🎯")
    st.page_link("pages/predictivo.py", label="Probar el simulador", icon=":material/arrow_forward:")
with c:
    ui.card("¿Y si fuera activo?", "El DAG, el efecto causal y sus trampas: qué pasa si ajustás por "
            "las variables equivocadas.", "🔀")
    st.page_link("pages/causal.py", label="Ver el análisis causal", icon=":material/arrow_forward:")

st.markdown("&nbsp;")
with st.container(border=True):
    st.markdown("#### La conclusión en una línea")
    ing, adj = ate["Ingenuo (sin ajustar)"], ate["Regresión backdoor"]
    st.markdown(
        f"Los activos tienen **{ui.fmt(abs(ing['ate']), 3)} puntos menos** de HbA1c en bruto, pero al comparar "
        f"personas parecidas (misma edad, educación, ingreso, hábitos…) la diferencia cae a "
        f"**{ui.fmt(adj['ate'], 3, signo=True)}**, con un intervalo que incluye el cero. Cerca del **80%** de la "
        "diferencia era *confusión*: los activos ya eran distintos antes de moverse. El modelo sirve para "
        "**detectar** a quién conviene hacerle un análisis; no prueba que moverse, por sí solo, baje la HbA1c.")
