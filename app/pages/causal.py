"""Módulo 3 · Simulación causal de políticas ("What-If")."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import data
import ui

ui.setup("causal")
cr, grid = data.causal(), data.cate_grid()
ate = cr["ate"]
ing, reg = ate["Ingenuo (sin ajustar)"], ate["Regresión backdoor"]
trampas = {t["ajuste"]: t for t in cr["trampas"]}

ui.hero("Módulo 3 · Simulación causal", "¿Y si esa persona empezara a moverse?",
        "Del P(Y | X) al P(Y | do(T)): qué cambiaría en la HbA1c si alguien pasara a cumplir ≥ 150 min/semana "
        "de actividad, comparando personas parecidas en todo lo demás.", estrellas=3)

# ---------------------------------------------------------------- el número central
c1, c2, c3 = st.columns([1, 1, 1.25])
with c1:
    ui.kpi("Diferencia cruda", f"{ui.fmt(ing['ate'], 3, signo=True)}",
           f"IC 95% [{ui.fmt(ing['ic_inf'], 3)}; {ui.fmt(ing['ic_sup'], 3)}] · excluye el 0")
with c2:
    ui.kpi("Efecto causal ajustado", f"{ui.fmt(reg['ate'], 3, signo=True)}",
           f"IC 95% [{ui.fmt(reg['ic_inf'], 3)}; {ui.fmt(reg['ic_sup'], 3)}] · incluye el 0")
with c3:
    sesgo = cr["sesgo_confusion"]
    st.markdown(
        f"""<div class="card"><div class="kpi-label">Sesgo de confusión</div>
        <div class="kpi" style="color:{ui.CORAL}">{ui.pct(sesgo / ing['ate'])}</div>
        <div class="kpi-sub">de la diferencia cruda se explicaba por <b>quiénes</b> son los activos (más jóvenes,
        más educados, con más ingreso), no por la actividad.</div></div>""", unsafe_allow_html=True)

st.markdown("&nbsp;")
tab_dag, tab_sim, tab_rob = st.tabs(["🔀 El DAG y sus trampas", "🧪 Simulador por perfil", "🛡️ ¿Qué tan sólido es?"])

# ---------------------------------------------------------------- DAG interactivo
with tab_dag:
    izq, der = st.columns([1.5, 1], gap="large")
    with der:
        st.markdown("##### ¿Por qué variables ajustás?")
        aj_z = st.toggle("Confusores Z (edad, educación, ingreso…)", value=True,
                         help="Bloquea los caminos traseros T ← Z → Y.")
        aj_m = st.toggle("Cintura (mediador)", value=False, help="T → cintura → HbA1c: parte del efecto.")
        aj_c = st.toggle("Diagnóstico previo de prediabetes (colisionador)", value=False,
                         help="T → diagnóstico ← HbA1c: un efecto común de ambos.")
        if not aj_z:
            est, titulo = ing, "Sin ajustar: comparación cruda"
            veredicto = ("bad", "Sesgado por confusión", "Los caminos T ← Z → Y siguen abiertos: los activos "
                         "difieren en edad, educación e ingreso, y esa diferencia se mezcla con el efecto.")
        else:
            clave = ("Z + mediador + colisionador" if aj_m and aj_c else "Z + mediador (cintura)" if aj_m
                     else "Z + colisionador (dx prediabetes)" if aj_c else "Z (backdoor correcto)")
            est, titulo = trampas[clave], clave
            if aj_m and aj_c:
                veredicto = ("bad", "Doble error", "Se bloquea el efecto que pasa por la cintura y se abre un "
                             "camino espurio por el colisionador.")
            elif aj_m:
                veredicto = ("warn", "Subestima el efecto total", "Ajustar por la cintura borra la parte del "
                             "efecto que pasa por la adiposidad (≈ −0,016): responde '¿qué efecto tiene a igual "
                             "cintura?', no el efecto de la política.")
            elif aj_c:
                veredicto = ("warn", "Sesgo de Berkson", "Condicionar en un efecto común de T y de Y abre el "
                             "camino T → C ← Y y crea una asociación espuria.")
            else:
                veredicto = ("ok", "Criterio backdoor ✔", "Se bloquean todos los caminos traseros sin tocar el "
                             "mediador ni el colisionador: es el efecto total de la actividad.")
        chip, rotulo, texto = veredicto
        st.markdown(
            f"""<div class="card" style="margin-top:8px"><span class="chip {chip}">{rotulo}</span>
            <div class="kpi" style="margin-top:8px">{ui.fmt(est['ate'], 3, signo=True)}</div>
            <div class="kpi-sub">IC 95% [{ui.fmt(est['ic_inf'], 3)}; {ui.fmt(est['ic_sup'], 3)}] · {titulo}</div>
            <p style="margin-top:10px">{texto}</p></div>""", unsafe_allow_html=True)
        st.caption("Las trampas se estiman sobre los 2.887 casos con cintura y diagnóstico observados, para que "
                   "solo cambie el ajuste.")

    with izq:
        def nodo(nombre: str, etiqueta: str, color: str, ajustado: bool, fuente: str = "white") -> str:
            borde = f'penwidth=3 color="{ui.TEXTO}"' if ajustado else f'penwidth=0 color="{color}"'
            return (f'"{nombre}" [label="{etiqueta}" style="filled,rounded" shape=box fillcolor="{color}" '
                    f'fontcolor="{fuente}" {borde}];')

        zcol = "#8d96a3"
        salto = "\\n"  # salto de línea dentro de la etiqueta DOT (fuera del f-string por Python 3.11)
        nodo_z = nodo("Z", f"Z · edad, sexo, etnia,{salto}educación, ingreso, hábitos", zcol, aj_z)
        nodo_u = nodo("U", f"U · dieta, genética{salto}(no observado)", "#ffffff", False, ui.TEXTO_2)
        dot = f"""digraph {{
  rankdir=TB; bgcolor="transparent"; nodesep=0.9; ranksep=0.75;
  node [fontname="Manrope" fontsize=16 margin="0.25,0.12"]; edge [color="#9aa4b2" arrowsize=0.9];
  {nodo_z}
  {nodo_u}
  {nodo("T", "Actividad física (T)", ui.AZUL, False)}
  {nodo("M", "Cintura (M)", ui.VERDE, aj_m)}
  {nodo("Y", "HbA1c (Y)", ui.CORAL, False)}
  {nodo("C", "Dx prediabetes (C)", "#6a4ce2", aj_c)}
  "U" [style="dashed,rounded" color="{ui.TEXTO_2}"];
  Z -> T [color="{'#c6ccd5' if aj_z else ui.CORAL}" penwidth={1 if aj_z else 2.2}];
  Z -> Y [color="{'#c6ccd5' if aj_z else ui.CORAL}" penwidth={1 if aj_z else 2.2}];
  T -> Y [color="{ui.AZUL}" penwidth=2.6];
  T -> M [color="{'#c6ccd5' if aj_m else ui.VERDE}" penwidth=2];
  M -> Y [color="{'#c6ccd5' if aj_m else ui.VERDE}" penwidth=2];
  T -> C [color="{ui.CORAL if aj_c else '#b9a9f0'}" penwidth={2.2 if aj_c else 1.4}];
  Y -> C [color="{ui.CORAL if aj_c else '#b9a9f0'}" penwidth={2.2 if aj_c else 1.4}];
  U -> T [style=dashed]; U -> Y [style=dashed];
  {{rank=same; Z; U}}
  {{rank=same; T; Y}}
  {{rank=same; M; C}}
}}"""
        st.graphviz_chart(dot, use_container_width=True)
        st.markdown("<p class='nota'>Borde negro: variable por la que se ajusta. Coral: camino que queda abierto y "
                    "sesga la estimación. Gris: camino bloqueado. La flecha azul es el efecto que queremos medir. "
                    "U (punteado) no se puede bloquear: es el supuesto de no confusión no medida.</p>",
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- simulador CATE
with tab_sim:
    izq, der = st.columns([1, 1.6], gap="large")
    with izq:
        st.markdown("##### Elegí un perfil")
        edad = st.slider("Edad", 50, 80, 60, key="c_edad")
        sexo = st.segmented_control("Sexo", ["Mujer", "Hombre"], default="Mujer", key="c_sexo") or "Mujer"
        pir = st.select_slider("Índice ingreso/pobreza", options=sorted(grid["pir"].unique()), value=2.5,
                               key="c_pir", help="1 = en la línea de pobreza; 5 = 5 veces o más.")
        fila = grid[(grid["edad"] == edad) & (grid["sexo_mujer"] == (sexo == "Mujer")) & (grid["pir"] == pir)].iloc[0]
        efecto, lo, hi = fila["cate"], fila["ic_inf"], fila["ic_sup"]
        incluye0 = lo <= 0 <= hi
        chip = "warn" if incluye0 else ("ok" if hi < 0 else "bad")
        texto = ("No se distingue de cero" if incluye0 else
                 "Efecto beneficioso" if hi < 0 else "Efecto desfavorable")
        st.markdown(
            f"""<div class="card"><div class="kpi-label">Si pasara a ser activa/o</div>
            <div class="kpi">{ui.fmt(efecto, 3, signo=True)}</div>
            <div class="kpi-sub">puntos de HbA1c · IC 95% [{ui.fmt(lo, 3)}; {ui.fmt(hi, 3)}]</div>
            <p style="margin-top:10px"><span class="chip {chip}">{texto}</span></p>
            <p class="nota">Para tener una referencia: el umbral de prediabetes está en 5,7%, y los programas
            intensivos de estilo de vida logran bajas del orden de décimas de punto.</p></div>""",
            unsafe_allow_html=True)
    with der:
        curva = grid[(grid["sexo_mujer"] == (sexo == "Mujer")) & (grid["pir"] == pir)].sort_values("edad")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[curva["edad"], curva["edad"][::-1]],
                                 y=np.r_[curva["ic_sup"], curva["ic_inf"][::-1]], fill="toself",
                                 fillcolor="rgba(138,180,255,.30)", line=dict(width=0), hoverinfo="skip",
                                 name="IC 95%"))
        fig.add_trace(go.Scatter(x=curva["edad"], y=curva["cate"], mode="lines", line=dict(color=ui.AZUL, width=3),
                                 name="Efecto estimado (CATE)",
                                 hovertemplate="Edad %{x}<br>efecto %{y:+.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[edad], y=[efecto], mode="markers",
                                 marker=dict(size=16, color="white", line=dict(color=ui.AZUL, width=3),
                                             symbol="star"), name="Tu perfil",
                                 hovertemplate="Tu perfil<br>%{y:+.3f}<extra></extra>"))
        fig.add_hline(y=0, line_color=ui.TEXTO_2, line_width=1)
        fig.update_layout(height=400, title=f"Efecto según la edad · {sexo.lower()}, ingreso {ui.fmt(pir, 1)}",
                          xaxis_title="Edad", yaxis_title="Cambio en HbA1c (puntos)")
        st.plotly_chart(fig, use_container_width=True)
    with st.expander("¿Cómo se calcula?"):
        st.markdown("Con **Double Machine Learning** (LinearDML de EconML): dos Random Forest predicen la HbA1c y "
                    "la actividad a partir de los confusores, y el efecto se estima sobre lo que queda sin explicar. "
                    "El efecto puede variar con la edad, el sexo y el ingreso (variables previas a la actividad). "
                    "La pendiente con la edad sugiere un efecto algo mayor entre los 50 y 65 años, pero **no es "
                    "significativa** (p ≈ 0,08).")
    dosis = cr["dosis"]
    st.info(f"**Dosis-respuesta:** 5 horas semanales de actividad recreativa frente a ninguna cambian la HbA1c en "
            f"{ui.fmt(dosis['efecto_5h'], 3, signo=True)} [{ui.fmt(dosis['ic_5h_inf'], 3)}; "
            f"{ui.fmt(dosis['ic_5h_sup'], 3)}] puntos.", icon="🕒")

# ---------------------------------------------------------------- robustez
with tab_rob:
    st.markdown("##### Semáforo de refutaciones")
    cols = st.columns(3)
    criterios = {"Causa común aleatoria": "Agregar un confusor de ruido no debe mover el efecto.",
                 "Tratamiento placebo": "Con un tratamiento al azar, el efecto debe caer a cero.",
                 "Submuestra del 80%": "En submuestras, el efecto debe mantenerse."}
    for col, r in zip(cols, cr["refutaciones"], strict=False):
        ok = r["aprobada"]
        with col:
            st.markdown(
                f"""<div class="card"><div class="semaforo"><div class="luz" style="background:{ui.OK if ok else ui.MAL}">
                </div><b>{r['prueba']}</b></div>
                <p style="margin-top:8px">{criterios.get(r['prueba'], '')}</p>
                <p class="nota">Nuevo efecto {ui.fmt(r['efecto_nuevo'], 4, signo=True)} · p = {ui.fmt(r['p'], 2)}</p>
                <span class="chip {'ok' if ok else 'bad'}">{'Aprobada' if ok else 'Falla'}</span></div>""",
                unsafe_allow_html=True)

    st.markdown("&nbsp;")
    izq, der = st.columns([1.3, 1], gap="large")
    with izq:
        st.markdown("##### Todas las estimaciones")
        nombres = list(ate.keys())[::-1]
        fig = go.Figure()
        for n in nombres:
            e = ate[n]
            color = ui.CORAL if n.startswith("Ingenuo") else ui.AZUL
            fig.add_trace(go.Scatter(x=[e["ic_inf"], e["ic_sup"]], y=[n, n], mode="lines",
                                     line=dict(color=color, width=4), hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=[e["ate"]], y=[n], mode="markers", marker=dict(color=color, size=12,
                                     line=dict(color="white", width=2)), showlegend=False,
                                     hovertemplate=f"{n}<br>ATE %{{x:+.3f}}<br>IC [{e['ic_inf']:+.3f}; "
                                                   f"{e['ic_sup']:+.3f}]<extra></extra>"))
        fig.add_vline(x=0, line_color=ui.TEXTO_2)
        fig.update_layout(height=380, xaxis_title="Efecto sobre la HbA1c (puntos) · IC 95%",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Solo la comparación cruda (coral) excluye el cero.")
    with der:
        st.markdown("##### ¿Y si faltara un confusor?")
        su = cr["sensibilidad_U"]
        heat = go.Figure(go.Heatmap(
            z=su["valores"], x=[c.replace("sobre Y = ", "") for c in su["columnas"]],
            y=[f.replace("sobre T = ", "") for f in su["filas"]], zmid=0,
            colorscale=[[0, ui.AZUL], [0.5, "#f4f6f9"], [1, ui.CORAL]],
            text=[[f"{v:+.3f}" for v in fila] for fila in su["valores"]], texttemplate="%{text}",
            hovertemplate="fuerza sobre T %{y} · sobre Y %{x}<br>ATE %{z:+.3f}<extra></extra>", showscale=False))
        heat.update_xaxes(type="category")
        heat.update_yaxes(type="category")
        heat.update_layout(height=300, xaxis_title="Fuerza de U sobre la HbA1c",
                           yaxis_title="Fuerza de U sobre la actividad", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(heat, use_container_width=True)
        st.caption("Aun con un confusor oculto fuerte, no aparece un efecto beneficioso relevante.")
