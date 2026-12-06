"""Sistema visual de la app: paleta plateada y celeste, componentes y plantilla de Plotly."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------------------------------------------------------------- tokens
AZUL = "#2e5bd8"        # línea principal (cobalto)
CELESTE = "#8ab4ff"
CELESTE_SUAVE = "#dbe7ff"
CORAL = "#e0703c"       # contraste (inactivos, estimación ingenua)
VERDE = "#1fa39a"       # tercera serie
PLATA_1 = "#f7f8fa"
PLATA_2 = "#e2e6ec"
PLATA_3 = "#c6ccd5"
TEXTO = "#1c2333"
TEXTO_2 = "#5b6575"
OK, ALERTA, MAL = "#1f9d55", "#c98a04", "#c0392b"

FONT = "Manrope, system-ui, -apple-system, Segoe UI, sans-serif"

# ---------------------------------------------------------------- estrella con cara (motivo de la app)
def estrella(size: int = 28, color: str = AZUL, fill: str = "#ffffff", cara: bool = True, rot: int = 0) -> str:
    ojos = (f'<path d="M10.2 14.2c.6-.9 1.7-.9 2.2 0" stroke="{color}" stroke-width="1" fill="none" '
            f'stroke-linecap="round"/><path d="M15.6 14.2c.6-.9 1.7-.9 2.2 0" stroke="{color}" '
            f'stroke-width="1" fill="none" stroke-linecap="round"/>') if cara else ""
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 28 28" style="transform:rotate({rot}deg)">'
            f'<path d="M14 2.6c1 0 1.7 3.6 2.9 5.8 1 1.9 6.3 1.4 7.2 2.6.8 1.2-3.6 3.9-4.2 5.8-.6 2 1.9 6.9 '
            f'.9 7.8-1 .9-5.1-2.6-6.8-2.6s-5.8 3.5-6.8 2.6c-1-.9 1.5-5.8.9-7.8-.6-1.9-5-4.6-4.2-5.8.9-1.2 '
            f'6.2-.7 7.2-2.6C12.3 6.2 13 2.6 14 2.6z" fill="{fill}" stroke="{color}" stroke-width="1.1" '
            f'stroke-linejoin="round"/>{ojos}</svg>')


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select, label {{
  font-family: {FONT} !important;
}}
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(1200px 500px at 85% -10%, #ffffff 0%, rgba(255,255,255,0) 60%),
    linear-gradient(160deg, #f3f5f8 0%, #e6e9ee 55%, #dde1e8 100%);
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #f4f6f9 0%, #e1e5eb 100%);
  border-right: 1px solid {PLATA_3};
}}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}
h1, h2, h3, h4 {{ color: {TEXTO}; letter-spacing: -0.01em; }}
h1 {{ font-weight: 800 !important; }}
h2, h3 {{ font-weight: 700 !important; }}
p, li {{ color: {TEXTO}; }}

/* Tarjetas */
.card {{
  background: linear-gradient(150deg, rgba(255,255,255,0.95) 0%, rgba(240,243,247,0.9) 100%);
  border: 1px solid {PLATA_3}; border-radius: 18px; padding: 18px 20px;
  box-shadow: 0 1px 0 #fff inset, 0 6px 22px rgba(46,91,216,0.07);
  height: 100%;
}}
.card h4 {{ margin: 0 0 4px 0; font-size: 1.02rem; }}
.card p {{ margin: 0; color: {TEXTO_2}; font-size: 0.92rem; line-height: 1.45; }}
.kpi {{ font-size: 2rem; font-weight: 800; color: {AZUL}; line-height: 1.1; }}
.kpi-label {{ font-size: 0.82rem; color: {TEXTO_2}; text-transform: uppercase; letter-spacing: .06em; font-weight: 700; }}
.kpi-sub {{ font-size: 0.85rem; color: {TEXTO_2}; margin-top: 2px; }}

/* Hero */
.hero {{
  position: relative; overflow: hidden; border-radius: 24px; padding: 34px 36px 30px;
  background: linear-gradient(135deg, #fbfcfd 0%, #e9edf3 45%, #d6dce5 100%);
  border: 1px solid {PLATA_3};
  box-shadow: 0 1px 0 #fff inset, 0 10px 30px rgba(28,35,51,0.08);
  margin-bottom: 18px;
}}
.hero .eyebrow {{ color: {AZUL}; font-weight: 700; font-size: .85rem; letter-spacing: .08em; text-transform: uppercase; }}
.hero h1 {{ font-size: 2.35rem; margin: 6px 0 8px; line-height: 1.12; max-width: 760px; }}
.hero p {{ color: {TEXTO_2}; font-size: 1.04rem; max-width: 700px; margin: 0; }}
.hero .deco {{ position: absolute; right: 28px; top: 18px; opacity: .95; }}
.hero .arco {{ position: absolute; right: -40px; bottom: -120px; width: 360px; height: 360px;
  border: 1.4px solid {CELESTE}; border-radius: 50%; border-left-color: transparent; border-bottom-color: transparent; }}

/* Chips y etiquetas */
.chip {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700;
  background: {CELESTE_SUAVE}; color: {AZUL}; margin-right: 6px; }}
.chip.ok {{ background: #dcf3e6; color: {OK}; }}
.chip.warn {{ background: #fbeed0; color: {ALERTA}; }}
.chip.bad {{ background: #f8dcd8; color: {MAL}; }}
.nota {{ font-size: .84rem; color: {TEXTO_2}; }}
.semaforo {{ display:flex; align-items:center; gap:10px; }}
.luz {{ width: 14px; height: 14px; border-radius: 50%; box-shadow: 0 0 0 4px rgba(31,157,85,.15); }}

/* Controles */
.stButton > button, .stDownloadButton > button, [data-testid="stPageLink"] a {{
  border-radius: 12px !important; font-weight: 700 !important;
}}
.stButton > button[kind="primary"] {{ background: {AZUL}; border-color: {AZUL}; }}
[data-testid="stMetric"] {{
  background: rgba(255,255,255,.8); border: 1px solid {PLATA_3}; border-radius: 16px; padding: 12px 16px;
}}
[data-testid="stMetricValue"] {{ color: {AZUL}; font-weight: 800; }}
[data-testid="stExpander"] {{ background: rgba(255,255,255,.6); border-radius: 14px; border: 1px solid {PLATA_3}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background: rgba(255,255,255,.55); border-radius: 12px 12px 0 0; padding: 8px 16px; font-weight: 700; }}
.stTabs [aria-selected="true"] {{ background: #fff; color: {AZUL}; }}
[data-testid="stSidebarNav"] a span {{ font-weight: 600; }}

/* Pantallas angostas (celular, panel lateral abierto): las estrellas pasan arriba del texto */
@media (max-width: 760px) {{
  .hero {{ padding: 22px 20px 20px; }}
  .hero .deco {{ position: static; margin-bottom: 8px; }}
  .hero .arco {{ display: none; }}
  .hero h1 {{ font-size: 1.65rem; }}
  .hero p {{ font-size: .97rem; }}
  .kpi {{ font-size: 1.6rem; }}
}}
</style>
"""


def setup(title: str) -> None:
    """Configuración común de cada página."""
    st.markdown(CSS, unsafe_allow_html=True)
    pio.templates.default = "plata"
    st.session_state.setdefault("_titulo", title)


def hero(eyebrow: str, titulo: str, bajada: str, estrellas: int = 3) -> None:
    deco = "".join(estrella(s, rot=r, cara=(i % 2 == 0)) for i, (s, r) in
                   enumerate([(46, -8), (30, 14), (22, -20)][:estrellas]))
    st.markdown(f"""
<div class="hero">
  <div class="arco"></div>
  <div class="deco">{deco}</div>
  <div class="eyebrow">{eyebrow}</div>
  <h1>{titulo}</h1>
  <p>{bajada}</p>
</div>""", unsafe_allow_html=True)


def card(titulo: str, texto: str, icono: str = "") -> None:
    st.markdown(f'<div class="card"><h4>{icono} {titulo}</h4><p>{texto}</p></div>', unsafe_allow_html=True)


def kpi(label: str, valor: str, sub: str = "") -> None:
    st.markdown(f'<div class="card"><div class="kpi-label">{label}</div><div class="kpi">{valor}</div>'
                f'<div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)


def fmt(x: float, dec: int = 3, signo: bool = False) -> str:
    """Número con coma decimal, como en el informe."""
    s = f"{x:+.{dec}f}" if signo else f"{x:.{dec}f}"
    return s.replace("-", "−").replace(".", ",")


def pct(x: float, dec: int = 0) -> str:
    return f"{x * 100:.{dec}f}%".replace(".", ",")


# ---------------------------------------------------------------- plantilla de Plotly
pio.templates["plata"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, color=TEXTO, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.55)",
    colorway=[AZUL, CORAL, VERDE],
    xaxis=dict(gridcolor="#e3e7ed", zerolinecolor=PLATA_3, linecolor=PLATA_3, ticks=""),
    yaxis=dict(gridcolor="#e3e7ed", zerolinecolor=PLATA_3, linecolor=PLATA_3, ticks=""),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor=PLATA_3, font=dict(family=FONT, color=TEXTO)),
    legend=dict(bgcolor="rgba(255,255,255,0)", orientation="h", yanchor="top", y=-0.24, x=0),
    margin=dict(l=10, r=10, t=40, b=10),
    title=dict(font=dict(size=15, color=TEXTO), x=0, xanchor="left"),
))
pio.templates.default = "plata"
