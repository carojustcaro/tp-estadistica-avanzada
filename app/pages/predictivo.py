"""Módulo 2 · Simulador predictivo ("What-Is"): probabilidad de prediabetes para un perfil."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

import data

ui.setup("predictivo")
meta = data.meta()
R, CATS = meta["rangos"], meta["categorias"]


def med(v: str) -> float:
    return float(R[v]["mediana"])


BASE = {
    "p_edad": 63, "p_sexo": "Mujer", "p_etnia": "Blanco no hispano", "p_educ": "4_Terciario/incompleto",
    "p_civil": "Casado/convive", "p_nacido": True, "p_seguro": True, "p_informa_ingreso": True,
    "p_pir": round(med("pir"), 1), "p_mvpa": 210, "p_sed": int(med("sedentario_min_dia")),
    "p_sueno": round(med("horas_sueno"), 1), "p_tabaco": "Nunca", "p_alcohol": "Ocasional",
    "p_cintura": int(med("cintura")), "p_pas": int(med("pas")), "p_pad": int(med("pad")),
    "p_col": int(med("col_total")), "p_hdl": int(med("hdl")), "p_pcr": 2.0,
    "p_ecv": False, "p_artritis": False, "p_cancer": False, "p_hta": False,
}
PRESETS = {
    "🌿 Bajo riesgo": {"p_edad": 52, "p_etnia": "Blanco no hispano", "p_educ": "5_Universitario+", "p_mvpa": 300,
                       "p_cintura": 84, "p_hdl": 75, "p_pcr": 0.8, "p_alcohol": "Frecuente", "p_pas": 115,
                       "p_pad": 72, "p_hta": False},
    "⚖️ Perfil típico": {},
    "🔥 Alto riesgo": {"p_edad": 74, "p_etnia": "Negro no hispano", "p_educ": "2_9-11 grado", "p_mvpa": 0,
                       "p_cintura": 118, "p_hdl": 38, "p_pcr": 8.0, "p_alcohol": "No bebe", "p_pas": 145,
                       "p_pad": 82, "p_hta": True, "p_nacido": True},
}
for k, v in BASE.items():
    st.session_state.setdefault(k, v)


def aplicar(nombre: str) -> None:
    for k, v in (BASE | PRESETS[nombre]).items():
        st.session_state[k] = v


ui.hero("Módulo 2 · Simulador predictivo", "¿Qué probabilidad de prediabetes estima el modelo?",
        "Armá un perfil y mirá la probabilidad de tener HbA1c ≥ 5,7% que calcula la logística Lasso, "
        "su incertidumbre y qué variables la empujan.", estrellas=3)

st.markdown("**Empezá con un perfil de ejemplo** o editá los valores a mano:")
b = st.columns(len(PRESETS) + 2)
for i, nombre in enumerate(PRESETS):
    b[i].button(nombre, on_click=aplicar, args=(nombre,), use_container_width=True)

izq, der = st.columns([1.15, 1], gap="large")

# ---------------------------------------------------------------- entradas
with izq:
    with st.container(border=True):
        st.markdown("##### 👤 Persona")
        a1, a2 = st.columns(2)
        a1.slider("Edad", 50, 80, key="p_edad")
        a2.segmented_control("Sexo", ["Mujer", "Hombre"], key="p_sexo")
        a1.selectbox("Etnia", CATS["etnia"], key="p_etnia")
        a2.selectbox("Educación", CATS["educacion"], key="p_educ", format_func=lambda s: s.split("_", 1)[1])
        a1.selectbox("Estado civil", CATS["estado_civil"], key="p_civil")
        a2.toggle("Nacido/a en EE.UU.", key="p_nacido")
        a2.toggle("Tiene seguro de salud", key="p_seguro")
        informa = a1.toggle("Informa su ingreso", key="p_informa_ingreso",
                            help="Si no lo informa, el modelo imputa el ingreso y usa el indicador de faltante.")
        if informa:
            st.slider("Índice ingreso/pobreza", 0.0, 5.0, step=0.1, key="p_pir",
                      help="Ingreso familiar / línea de pobreza. 1 = en la línea; 5 = 5 veces o más.")

    with st.container(border=True):
        st.markdown("##### 🏃 Hábitos")
        h1, h2 = st.columns(2)
        h1.slider("Actividad moderada a vigorosa (min/semana)", 0, 1200, step=10, key="p_mvpa",
                  help="La vigorosa cuenta doble. 150 min es la recomendación de la OMS.")
        h2.slider("Tiempo sentado (min/día)", 60, 900, step=15, key="p_sed")
        h1.slider("Horas de sueño", 3.0, 12.0, step=0.5, key="p_sueno")
        h2.selectbox("Tabaquismo", CATS["tabaquismo"], key="p_tabaco")
        h2.selectbox("Alcohol", [c for c in CATS["alcohol"] if c != "No informado"], key="p_alcohol")

    with st.container(border=True):
        st.markdown("##### 🩺 Mediciones y antecedentes")
        m1, m2 = st.columns(2)
        m1.slider("Cintura (cm)", 60, 150, key="p_cintura")
        m2.slider("Colesterol HDL (mg/dL)", 20, 120, key="p_hdl")
        m1.slider("Presión sistólica (mmHg)", 90, 190, key="p_pas")
        m2.slider("Presión diastólica (mmHg)", 40, 110, key="p_pad")
        m1.slider("Colesterol total (mg/dL)", 100, 320, key="p_col")
        m2.slider("PCR ultrasensible (mg/L)", 0.1, 30.0, step=0.1, key="p_pcr",
                  help="Proteína C reactiva: marcador de inflamación.")
        t1, t2 = st.columns(2)
        t1.toggle("Hipertensión diagnosticada", key="p_hta")
        t1.toggle("Enfermedad cardiovascular", key="p_ecv")
        t2.toggle("Artritis", key="p_artritis")
        t2.toggle("Cáncer", key="p_cancer")

ss = st.session_state
mvpa = float(ss.p_mvpa)
perfil = pd.DataFrame([{
    "edad": ss.p_edad, "pir": ss.p_pir if ss.p_informa_ingreso else np.nan, "log_mvpa": np.log1p(mvpa),
    "sedentario_min_dia": ss.p_sed, "horas_sueno": ss.p_sueno, "cintura": ss.p_cintura, "pas": ss.p_pas,
    "pad": ss.p_pad, "col_total": ss.p_col, "hdl": ss.p_hdl, "log_pcr": np.log(ss.p_pcr),
    "activo": float(mvpa >= 150), "sexo_mujer": float(ss.p_sexo == "Mujer"), "nacido_eeuu": float(ss.p_nacido),
    "seguro_salud": float(ss.p_seguro), "ecv_previa": float(ss.p_ecv), "artritis": float(ss.p_artritis),
    "cancer": float(ss.p_cancer), "dx_hipertension": float(ss.p_hta),
    "pir_faltante": float(not ss.p_informa_ingreso),
    "etnia": ss.p_etnia, "educacion": ss.p_educ, "estado_civil": ss.p_civil, "tabaquismo": ss.p_tabaco,
    "alcohol": ss.p_alcohol,
}])[data.FEATURES]

p = float(data.modelo().predict_proba(perfil)[:, 1][0])
boot = np.array([m.predict_proba(perfil)[:, 1][0] for m in data.modelos_bootstrap()])
lo, hi = np.percentile(boot, [2.5, 97.5])
base = meta["tasa_base"]

# ---------------------------------------------------------------- resultado
with der:
    with st.container(border=True):
        st.markdown("##### 🎯 Probabilidad estimada de HbA1c ≥ 5,7%")
        gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=p * 100,
            number=dict(suffix="%", valueformat=".0f", font=dict(size=46, color=ui.AZUL)),
            delta=dict(reference=base * 100, valueformat=".0f", suffix=" pp vs. promedio",
                       increasing=dict(color=ui.CORAL), decreasing=dict(color=ui.VERDE)),
            gauge=dict(
                axis=dict(range=[0, 100], ticksuffix="%", tickcolor=ui.PLATA_3),
                bar=dict(color=ui.AZUL, thickness=0.28), bgcolor="white", borderwidth=0,
                steps=[dict(range=[0, 35], color="#e6f4ee"), dict(range=[35, 65], color="#eef1f6"),
                       dict(range=[65, 100], color="#fbe9e1")],
                threshold=dict(line=dict(color=ui.TEXTO, width=2), thickness=0.8, value=base * 100)),
        ))
        gauge.update_layout(height=270, margin=dict(l=45, r=45, t=20, b=0))
        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
        nivel = "bajo" if p < 0.35 else ("intermedio" if p < 0.65 else "alto")
        chip = {"bajo": "ok", "intermedio": "warn", "alto": "bad"}[nivel]
        st.markdown(
            f"<span class='chip {chip}'>Riesgo {nivel}</span>"
            f"<span class='chip'>IC 95%: {ui.pct(lo)} – {ui.pct(hi)}</span>"
            f"<p class='nota' style='margin-top:8px'>De cada 100 personas con este perfil, el modelo espera que "
            f"alrededor de <b>{round(p * 100)}</b> tengan prediabetes o más. La línea negra marca el promedio de la "
            f"muestra ({ui.pct(base)}). El intervalo sale de {meta['n_bootstrap']} re-ajustes bootstrap del modelo.</p>",
            unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("##### 🧭 ¿Qué la empuja?")
        contrib = data.contribuciones(perfil)
        contrib = contrib[contrib.abs() > 1e-6]
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8).iloc[::-1]
        if top.empty:
            st.info("Este perfil coincide con el promedio en todas las variables que usa el modelo.")
        else:
            nombres = [data.ETIQUETAS.get(v, v) for v in top.index]
            colores = [ui.CORAL if v > 0 else ui.AZUL for v in top.values]
            fig = go.Figure(go.Bar(
                x=top.values, y=nombres, orientation="h", marker=dict(color=colores, cornerradius=4),
                hovertemplate="%{y}<br>aporte al log-odds: %{x:+.2f}<extra></extra>"))
            fig.add_vline(x=0, line_color=ui.PLATA_3)
            fig.update_layout(height=330, xaxis_title="← baja el riesgo · sube el riesgo →", showlegend=False,
                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown("<p class='nota'>Aporte de cada variable respecto de una persona promedio. Como el modelo es "
                    "lineal en el log-odds, la descomposición es exacta.</p>", unsafe_allow_html=True)

with st.expander("🤔 ¿Por qué mover la actividad física casi no cambia la probabilidad?"):
    st.markdown(
        "Porque el Lasso llevó a cero el coeficiente de *cumplir ≥ 150 min/semana*: conociendo la cintura, la "
        "edad, la etnia y el HDL, saber si alguien es activo **no agrega información** para predecir. Eso no "
        "responde si *hacerlo* activo cambiaría su HbA1c: esa pregunta es causal y está en "
        "**¿Y si fuera activo?**.")
    st.page_link("pages/causal.py", label="Ir al análisis causal", icon=":material/arrow_forward:")

with st.expander("📏 ¿Qué tan bueno es el modelo?"):
    t = data.torneo()
    st.markdown(f"En el conjunto de prueba (635 personas que el modelo nunca vio): **AUC = {ui.fmt(meta['auc_test'], 3)}** "
                f"y error de calibración **{ui.fmt(meta['ece_test'], 3)}**. Ordena bien a las personas, pero con una "
                "señal moderada: sirve para **priorizar a quién hacerle un análisis**, no para diagnosticar.")
    st.dataframe(t[["ROC_AUC", "PR_AUC", "F1", "Brier", "ECE"]].round(3), use_container_width=True)

st.caption("Herramienta educativa basada en NHANES 2017–2020. No reemplaza una consulta ni un análisis de laboratorio.")
