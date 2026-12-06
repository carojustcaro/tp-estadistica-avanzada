"""Carga (cacheada) de los artefactos auditados. La app no reentrena modelos."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import BIN_FEATURES, CAT_FEATURES, FEATURES, NUM_FEATURES  # noqa: E402

ETIQUETAS = {
    "edad": "Edad (años)", "pir": "Índice ingreso/pobreza", "log_mvpa": "Actividad física (log min/sem)",
    "sedentario_min_dia": "Sedentarismo (min/día)", "horas_sueno": "Horas de sueño", "cintura": "Cintura (cm)",
    "pas": "Presión sistólica", "pad": "Presión diastólica", "col_total": "Colesterol total",
    "hdl": "Colesterol HDL", "log_pcr": "PCR (log)", "activo": "Cumple ≥ 150 min/sem",
    "sexo_mujer": "Mujer", "nacido_eeuu": "Nacido en EE.UU.", "seguro_salud": "Tiene seguro de salud",
    "ecv_previa": "Enfermedad cardiovascular previa", "artritis": "Artritis", "cancer": "Cáncer",
    "dx_hipertension": "Hipertensión diagnosticada", "pir_faltante": "No informó ingreso",
    "etnia": "Etnia", "educacion": "Educación", "estado_civil": "Estado civil", "tabaquismo": "Tabaquismo",
    "alcohol": "Alcohol", "hba1c": "HbA1c (%)", "imc": "IMC", "peso": "Peso (kg)", "mvpa_min": "Actividad (min/sem)",
    "PC1": "PC1 · adiposidad e inflamación", "PC2": "PC2 · presión arterial",
}


@st.cache_data(show_spinner=False)
def cohorte() -> pd.DataFrame:
    df = pd.read_csv(ART / "cohorte_app.csv", index_col="SEQN")
    df["grupo_actividad"] = np.where(df["activo"] == 1, "Activos", "Inactivos")
    df["grupo_hba1c"] = np.where(df["prediabetes_plus"] == 1, "Prediabetes o más", "Menor a 5,7%")
    df["sexo"] = np.where(df["sexo_mujer"] == 1, "Mujer", "Hombre")
    return df


@st.cache_data(show_spinner=False)
def meta() -> dict:
    return json.loads((ART / "app_meta.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def causal() -> dict:
    return json.loads((ART / "causal_results.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def cate_grid() -> pd.DataFrame:
    return pd.read_csv(ART / "cate_grid.csv")


@st.cache_data(show_spinner=False)
def torneo() -> pd.DataFrame:
    return pd.read_csv(ART / "torneo_test.csv", index_col=0)


@st.cache_resource(show_spinner=False)
def modelo():
    return joblib.load(ART / "modelo_predictivo.joblib")


@st.cache_resource(show_spinner=False)
def modelos_bootstrap():
    return joblib.load(ART / "modelo_bootstrap.joblib")


@st.cache_resource(show_spinner=False)
def pca():
    return joblib.load(ART / "pca.joblib")


@st.cache_data(show_spinner=False)
def media_train_transformada() -> pd.Series:
    """Valor medio de cada columna del diseño (ya transformada) en Train: referencia de las contribuciones."""
    df = cohorte()
    prep = modelo().named_steps["prep"]
    x = prep.transform(df.loc[df["particion"] == "Train", FEATURES])
    return pd.Series(np.asarray(x).mean(axis=0), index=prep.get_feature_names_out())


def contribuciones(perfil: pd.DataFrame) -> pd.Series:
    """Aporte de cada variable al log-odds del perfil, respecto del promedio de Train.

    Con un modelo lineal en el log-odds la descomposición es exacta:
    logit(p) − logit(p̄) = Σ β_j (x_j − x̄_j).
    """
    m = modelo()
    prep, lr = m.named_steps["prep"], m.named_steps["modelo"]
    nombres = prep.get_feature_names_out()
    x = pd.Series(np.asarray(prep.transform(perfil[FEATURES]))[0], index=nombres)
    aporte = pd.Series(lr.coef_[0], index=nombres) * (x - media_train_transformada())
    # Agrupar las dummies en su variable original
    origen = {n: next((c for c in CAT_FEATURES if n.startswith(c + "_")), n) for n in nombres}
    return aporte.groupby(origen).sum()


__all__ = ["BIN_FEATURES", "CAT_FEATURES", "ETIQUETAS", "FEATURES", "NUM_FEATURES", "causal", "cate_grid",
           "cohorte", "contribuciones", "meta", "modelo", "modelos_bootstrap", "pca", "torneo"]
