"""Módulo 1 · Diagnóstico y exploración: filtros, distribuciones y mapa PCA."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
import ui

import data

ui.setup("diagnostico")
df, meta = data.cohorte(), data.meta()

ui.hero("Módulo 1 · Diagnóstico y exploración", "Explorá la muestra",
        "Elegí un subgrupo y mirá cómo se distribuye la HbA1c, quiénes son activos y dónde cae cada persona "
        "en el mapa de componentes principales.", estrellas=2)

# ---------------------------------------------------------------- filtros
with st.container(border=True):
    st.markdown("**Filtros**")
    f1, f2, f3, f4 = st.columns([1.3, 1, 1.6, 1])
    with f1:
        edad = st.slider("Edad", 50, 80, (50, 80), help="NHANES registra 80 para todas las personas de 80 o más.")
    with f2:
        sexo = st.segmented_control("Sexo", ["Mujer", "Hombre"], selection_mode="multi",
                                    default=["Mujer", "Hombre"])
    with f3:
        etnias = sorted(df["etnia"].unique())
        etnia = st.multiselect("Etnia", etnias, default=etnias, placeholder="Todas")
    with f4:
        actividad = st.segmented_control("Actividad", ["Activos", "Inactivos"], selection_mode="multi",
                                         default=["Activos", "Inactivos"],
                                         help="Activo: cumple ≥ 150 min/semana de actividad moderada a vigorosa.")

mask = (df["edad"].between(*edad) & df["sexo"].isin(sexo or []) & df["etnia"].isin(etnia or [])
        & df["grupo_actividad"].isin(actividad or []))
sub = df[mask]

if sub.empty:
    st.info("Ningún caso cumple esos filtros. Probá ampliar el rango de edad o sumar grupos. ✨")
    st.stop()

filtrado = len(sub) < len(df)  # los deltas solo tienen sentido si hay un subgrupo
k1, k2, k3, k4 = st.columns(4)
k1.metric("Personas", f"{len(sub):,}".replace(",", "."),
          f"{len(sub) / len(df):.0%} de la muestra" if filtrado else None, delta_color="off")
k2.metric("Prediabetes o más", ui.pct(sub["prediabetes_plus"].mean()),
          f"{(sub['prediabetes_plus'].mean() - meta['tasa_base']) * 100:+.1f} pp vs. total".replace(".", ",")
          if filtrado else None, delta_color="inverse")
k3.metric("HbA1c media", f"{ui.fmt(sub['hba1c'].mean(), 2)}%",
          f"{ui.fmt(sub['hba1c'].mean() - df['hba1c'].mean(), 2, signo=True)} vs. total" if filtrado else None,
          delta_color="inverse")
k4.metric("Activos", ui.pct(sub["activo"].mean()))

tab_mapa, tab_dist, tab_datos = st.tabs(["🗺️ Mapa PCA", "📊 Distribuciones", "🧾 Datos"])

# ---------------------------------------------------------------- mapa PCA
with tab_mapa:
    c1, c2 = st.columns([1, 3])
    with c1:
        color_por = st.radio("Colorear por", ["Prediabetes", "Actividad", "HbA1c (continua)", "Edad"],
                             help="El PCA se ajustó solo con Train y se aplica igual a todos los casos.")
        biplot = st.toggle("Mostrar cargas (biplot)", value=True,
                           help="Las flechas muestran qué variable empuja cada componente.")
        var = meta["pca_varianza"]
        st.markdown(f"<p class='nota'>PC1 explica {ui.pct(var[0])} de la varianza y PC2 {ui.pct(var[1])}. "
                    "Cada punto es una persona.</p>", unsafe_allow_html=True)
        with st.expander("¿Cómo leer el mapa?"):
            st.markdown("- **Hacia la derecha** (PC1): más cintura, peso, IMC y PCR; menos HDL.\n"
                        "- **Hacia arriba** (PC2): presión arterial más alta.\n"
                        "- Si los puntos de prediabetes se corren a la derecha, el riesgo acompaña a la adiposidad.")
    with c2:
        muestra = sub.sample(min(len(sub), 2500), random_state=1)
        hover = {"edad": True, "hba1c": ":.1f", "cintura": ":.0f", "PC1": ":.2f", "PC2": ":.2f",
                 "grupo_actividad": True}
        if color_por == "Prediabetes":
            fig = px.scatter(muestra, x="PC1", y="PC2", color="grupo_hba1c", hover_data=hover, opacity=0.7,
                             color_discrete_map={"Prediabetes o más": ui.AZUL, "Menor a 5,7%": ui.VERDE},
                             labels=data.ETIQUETAS | {"grupo_hba1c": ""})
        elif color_por == "Actividad":
            fig = px.scatter(muestra, x="PC1", y="PC2", color="grupo_actividad", hover_data=hover, opacity=0.7,
                             color_discrete_map={"Activos": ui.AZUL, "Inactivos": ui.CORAL},
                             labels=data.ETIQUETAS | {"grupo_actividad": ""})
        else:
            col = "hba1c" if color_por.startswith("HbA1c") else "edad"
            fig = px.scatter(muestra, x="PC1", y="PC2", color=col, hover_data=hover, opacity=0.8,
                             color_continuous_scale=["#dbe7ff", "#8ab4ff", ui.AZUL, "#132f7a"],
                             range_color=(4.5, 7) if col == "hba1c" else None, labels=data.ETIQUETAS)
        fig.update_traces(marker=dict(size=6, line=dict(width=0.6, color="white"),
                                      opacity=0.45 if biplot else 0.75))
        if biplot:
            # Cargas como correlaciones variable-componente: autovector × sqrt(autovalor).
            # Con variables estandarizadas, autovalor_k = proporción de varianza_k × cantidad de variables.
            cargas, var = meta["pca_cargas"], meta["pca_varianza"]
            raiz = [(v * len(cargas)) ** 0.5 for v in var]
            escala = 4.2
            puntas = []  # (x, y, nombre) de las variables bien representadas
            for v, (l1, l2) in cargas.items():
                c1_, c2_ = l1 * raiz[0], l2 * raiz[1]
                if (c1_ ** 2 + c2_ ** 2) ** 0.5 < 0.35:
                    continue
                x, y = c1_ * escala, c2_ * escala
                puntas.append((x, y, data.ETIQUETAS.get(v, v).split(" (")[0]))
                fig.add_annotation(x=x, y=y, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y", text="",
                                   showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=2, arrowcolor="#132f7a")
            # Agrupar etiquetas de flechas casi superpuestas (p. ej. peso, cintura e IMC) en una sola
            grupos: list[list[tuple[float, float, str]]] = []
            for pt in puntas:
                for g in grupos:
                    if ((g[0][0] - pt[0]) ** 2 + (g[0][1] - pt[1]) ** 2) ** 0.5 < 0.9:
                        g.append(pt)
                        break
                else:
                    grupos.append([pt])
            for g in grupos:
                gx, gy = max(p[0] for p in g) if g[0][0] > 0 else min(p[0] for p in g), sum(p[1] for p in g) / len(g)
                fig.add_annotation(x=gx * 1.12, y=gy * 1.12, xref="x", yref="y", showarrow=False,
                                   text=" · ".join(p[2] for p in g), font=dict(size=12, color="#132f7a"),
                                   bgcolor="rgba(255,255,255,.88)", borderpad=3,
                                   xanchor="left" if gx > 0.5 else ("right" if gx < -0.5 else "center"))
        fig.update_layout(height=520, xaxis_title=data.ETIQUETAS["PC1"], yaxis_title=data.ETIQUETAS["PC2"])
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- distribuciones
with tab_dist:
    opciones = ["hba1c", "cintura", "imc", "hdl", "pas", "edad", "pir", "mvpa_min", "horas_sueno"]
    c1, c2 = st.columns([1, 3])
    with c1:
        variable = st.selectbox("Variable", opciones, format_func=lambda v: data.ETIQUETAS.get(v, v))
        comparar = st.radio("Comparar entre", ["Activos e inactivos", "Grupos étnicos", "Sexo"])
        st.markdown("<p class='nota'>Pasá el mouse por las cajas para ver mediana, cuartiles y extremos.</p>",
                    unsafe_allow_html=True)
    with c2:
        grupo = {"Activos e inactivos": "grupo_actividad", "Grupos étnicos": "etnia", "Sexo": "sexo"}[comparar]
        datos_v = sub.dropna(subset=[variable])
        if grupo == "grupo_actividad":
            fig = px.box(datos_v, x=grupo, y=variable, color=grupo, points=False,
                         color_discrete_map={"Activos": ui.AZUL, "Inactivos": ui.CORAL},
                         labels=data.ETIQUETAS | {grupo: ""})
        else:
            fig = px.box(datos_v, x=grupo, y=variable, points=False, labels=data.ETIQUETAS | {grupo: ""})
            fig.update_traces(marker_color=ui.AZUL, line_color=ui.AZUL, fillcolor="rgba(138,180,255,.35)")
        if variable == "hba1c":
            for y0, txt in [(5.7, "prediabetes 5,7%"), (6.5, "diabetes 6,5%")]:
                fig.add_hline(y=y0, line_dash="dot", line_color=ui.TEXTO_2, annotation_text=txt,
                              annotation_position="top right", annotation_font_size=11)
        fig.update_layout(height=460, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        resumen = datos_v.groupby(grupo)[variable].agg(["count", "mean", "median", "std"]).round(2)
        resumen.columns = ["n", "media", "mediana", "desvío"]
        st.dataframe(resumen, use_container_width=True)

# ---------------------------------------------------------------- tabla
with tab_datos:
    cols = ["edad", "sexo", "etnia", "educacion", "grupo_actividad", "mvpa_min", "hba1c", "cintura", "hdl",
            "pas", "particion"]
    vista = sub[cols].rename(columns=lambda c: data.ETIQUETAS.get(c, c))
    st.dataframe(vista, use_container_width=True, height=420)
    st.download_button("Descargar el subgrupo (CSV)", vista.to_csv().encode("utf-8"), "subgrupo_nhanes.csv",
                       "text/csv", icon=":material/download:")
    st.caption(f"Muestra analítica completa: {len(df):,} personas · Train {meta['n_train']:,} / Test {meta['n_test']:,}."
               .replace(",", "."))

