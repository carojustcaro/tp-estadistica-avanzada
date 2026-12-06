# Actividad física y control glucémico en adultos de 50+ años

[![Quality Gate](https://github.com/carojustcaro/tp-estadistica-avanzada/actions/workflows/quality-gate.yml/badge.svg)](https://github.com/carojustcaro/tp-estadistica-avanzada/actions/workflows/quality-gate.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Datos](https://img.shields.io/badge/datos-NHANES%202017--2020-informational)
![Estado](https://img.shields.io/badge/estado-Fase%205%20de%205-blue)
[![App en vivo](https://img.shields.io/badge/app-en%20vivo-2e5bd8?logo=streamlit&logoColor=white)](https://tpi-estadistica-avanzada-cu.streamlit.app/)

Trabajo Práctico Integrador de **Estadística Aplicada y Modelos de Regresión** (UCA, 2026). Modalidad individual.

| Pregunta | Tipo | Fase |
|---|---|---|
| ¿Quién tiene prediabetes o diabetes no diagnosticada (HbA1c ≥ 5,7%)? | Predictiva · $P(Y \mid X)$ | 3 |
| En adultos de 50+ sin diagnóstico de diabetes, ¿cuánto reduce la HbA1c cumplir ≥ 150 min/semana de actividad moderada a vigorosa? | Causal · $P(Y \mid do(T))$ | 4 |

**Datos:** [NHANES](https://wwwn.cdc.gov/nchs/nhanes/) 2017–marzo 2020 prepandemia (CDC). Encuesta nacional de EE.UU. con examen físico y laboratorio. Cohorte: **3.228 adultos de 50+ años** examinados, sin diabetes diagnosticada ni medicación hipoglucemiante, con HbA1c plausible (≥ 4%).

---

## Flujo del proyecto

```mermaid
flowchart LR
    A[CDC · 15 archivos .xpt] -->|src/data_download| B[Cohorte 50+ sin diagnóstico<br/>N = 3.228]
    B --> F1[Fase 1<br/>Faltantes · Contrastes · ANOVA]
    B -->|partición única 80/20| S[Train 2.539 · Test 635]
    S --> F2[Fase 2<br/>MCO · Gauss-Markov · VIF · PCA]
    S --> F3[Fase 3<br/>Torneo de 4 familias · calibración]
    S --> F4[Fase 4<br/>DAG · DoWhy · DML]
    F3 --> APP[Fase 5 · App]
    F4 --> APP
```

## Contrato de datos

| Rol causal | Variables |
|---|---|
| **Y** resultado | `hba1c` (%) · `prediabetes_plus` (HbA1c ≥ 5,7) |
| **T** tratamiento | `activo` (≥ 150 min/sem de actividad moderada a vigorosa, vigorosa × 2) · `mvpa_min` |
| **Z** confusores | edad, sexo, etnia, educación, índice ingreso/pobreza, estado civil, nacido en EE.UU., tabaquismo, alcohol, seguro de salud, ECV previa, artritis, cáncer |
| **M** mediadores | IMC, cintura, peso (no se ajustan para el efecto total) |
| **C** colisionadores | diagnóstico previo de prediabetes, análisis de glucosa en los últimos 3 años (nunca se condiciona) |

## Hallazgos hasta ahora

| Fase | Resultado principal |
|---|---|
| **1 · Faltantes** | No son MCAR (Little χ² = 590, p ≈ 6×10⁻¹⁶). MAR documentado: la educación predice los faltantes de ingreso, presión y alcohol. Ingreso con MNAR plausible → imputación + indicador. |
| **1 · Contrastes** | Activos vs. inactivos: −0,055 puntos de HbA1c (Welch p = 0,011), pero d = −0,09. La actividad depende de la educación (χ² p ≈ 10⁻¹³): confusor. |
| **1 · ANOVA** | HbA1c difiere por etnia (Welch F = 17,1, p ≈ 10⁻¹⁵; ω² = 0,02). Games-Howell: el grupo blanco no hispano es el más bajo. |
| **2 · MCO** | **Ajustando por confusores, el coeficiente de la actividad cae a −0,008 (p = 0,73).** La diferencia cruda era confusión. Resultado robusto a HC3, Huber, outliers y log(Y). |
| **2 · Supuestos** | Heterocedasticidad (BP p = 0,015) → HC3. Residuos con cola pesada (diabetes no diagnosticada, casos reales). VIF: peso/IMC/cintura colineales → solo cintura. |
| **2 · PCA** | PC1 adiposidad e inflamación (26%), PC2 presión arterial (14%), PC3 envejecimiento y sedentarismo (12%). |
| **3 · Torneo** | Gana la logística Lasso (AUC Test 0,656, ECE 0,04). El RF no supera al modelo lineal. Naive Bayes, mal calibrado (ECE 0,10). La actividad física no tiene valor predictivo (Lasso la lleva a 0; 20ª por permutación). |
| **4 · DAG y backdoor** | DoWhy identifica como conjunto de ajuste exactamente Z (sin el mediador ni el colisionador). Con un confusor no observado U el efecto no es identificable: se trabaja bajo el supuesto de no confusión no medida y se mide la sensibilidad. |
| **4 · ATE** | **No hay evidencia de efecto.** Ingenuo −0,053 [−0,095; −0,010] → regresión backdoor −0,011 [−0,055; 0,032], IPW −0,010, LinearDML −0,020, bosque causal −0,019; todos con IC que incluyen el 0. ~80% de la diferencia cruda era confusión. |
| **4 · Robustez** | Refutaciones aprobadas (causa común aleatoria, placebo, submuestra 80%). Estable ante U simulado, pesos muestrales, ingreso completo y T recreativa. Ajustar por la cintura (mediador) borra el efecto indirecto (≈ −0,016). |
| **4 · CATE** | Sin heterogeneidad significativa. Tendencia (p ≈ 0,08) a un efecto más favorable entre los 50 y 65 años. Dosis-respuesta: 5 h/semana de actividad recreativa, −0,01 [−0,04; +0,02]. |

El detalle de cada decisión, los supuestos violados y los experimentos fallidos están en [`BITACORA.md`](BITACORA.md).

## Estructura del repositorio

```
├── src/
│   ├── data_download.py   # descarga de los .xpt del CDC
│   ├── build_dataset.py   # cohorte y contrato de datos
│   ├── viability.py       # chequeo de viabilidad (Sprint 0)
│   ├── missing.py         # auditoría de faltantes: Little (EM), modelos MAR
│   ├── inference.py       # Welch, χ², ANOVA (Welch/Kruskal), Games-Howell
│   ├── preprocessing.py   # partición única y pipelines sin fuga
│   ├── regression.py      # MCO, Gauss-Markov, influencia, VIF
│   ├── models.py          # torneo: logística, Naive Bayes, CART, Random Forest
│   ├── causal.py          # DAG, DoWhy (backdoor, IPW, refutaciones), DML y CATE
│   └── export_app.py      # artefactos que consume la app
├── notebooks/
│   └── TP_Integrador_Final.ipynb   # notebook maestro (Restart & Run All)
├── tests/                 # pytest: lógica, contrato de la cohorte y anti-fuga
├── artifacts/             # modelos y resultados causales (los genera el notebook)
├── app/                   # web app en Streamlit (inicio, diagnóstico, predictivo, causal)
├── informe/               # informe técnico (informe_tpi.pdf) y su fuente HTML
├── BITACORA.md            # cuaderno de decisiones de ingeniería
└── .github/               # Quality Gate (CI) y plantillas de PR e issue
```

## Cómo reproducir

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (en Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
python -m src.data_download       # descarga los .xpt del CDC a data/raw/ (~27 MB)
python -m src.build_dataset       # arma la cohorte en data/processed/
python -m src.missing             # auditoría de faltantes (Fase 1.1)
ruff check .                      # estilo
pytest                            # tests (los de integración necesitan data/raw/)
jupyter nbconvert --to notebook --execute --inplace notebooks/TP_Integrador_Final.ipynb
```

Semilla fija (`random_state = 42`) en toda la aleatoriedad.

El informe técnico completo está en [`informe/informe_tpi.pdf`](informe/informe_tpi.pdf); se regenera con `python informe/generar_pdf.py` (requiere Microsoft Edge).

## Flujo de trabajo y calidad

Marco Scrum con los cuatro roles ejercidos por una persona (modalidad individual):
- **Project Lead:** issues por fase en milestones; cada cambio entra por PR a `main`.
- **Backend & ML:** módulos en `src/` con funciones testeables; el notebook solo orquesta y narra.
- **QA:** Quality Gate en GitHub Actions (`ruff` + `pytest`) y checklist de PR con veredicto `[APROBADO]` / `[BLOQUEADO]`. Tests anti-fuga: el preprocesamiento de Train no cambia al pasarle Test, y el PCA no se altera aunque Test se modifique.
- **Frontend:** web app en Streamlit con 3 módulos interactivos y tests de humo (`tests/test_app.py`).

## Web app

App interactiva en Streamlit con estética plateada y celeste, en cinco secciones:

| Sección | Qué permite |
|---|---|
| **Inicio** | La historia en 30 segundos: qué es la HbA1c, los hallazgos clave y la conclusión "predecir no es intervenir". |
| **Explorar los datos** (diagnóstico) | Filtrar la muestra, comparar distribuciones y proyectar a cada persona en el mapa PC1–PC2 con biplot. |
| **Simulador de riesgo** (What-Is) | Armar un perfil (o usar uno de ejemplo) y ver la probabilidad de HbA1c ≥ 5,7% con IC bootstrap y la explicación exacta por variable. |
| **¿Y si fuera activo?** (What-If) | DAG interactivo para ver qué pasa al ajustar por el mediador o el colisionador, CATE por perfil, todas las estimaciones, semáforo de refutaciones y sensibilidad a un confusor oculto. |
| **Cómo se hizo** | Método, limitaciones y descarga del informe. |

La app no reentrena modelos: usa los artefactos de `artifacts/`, que se regeneran con `python -m src.export_app`.

```bash
streamlit run app/streamlit_app.py
```

**App publicada:** [https://tpi-estadistica-avanzada-cu.streamlit.app/](https://tpi-estadistica-avanzada-cu.streamlit.app/)
