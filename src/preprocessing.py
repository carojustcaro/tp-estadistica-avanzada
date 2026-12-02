"""Partición Train/Test y preprocesamiento sin fuga de datos.

Reglas (BITACORA Entrada 2.1):
- La partición se hace UNA vez, antes de imputar o escalar: 80/20 estratificada por
  `prediabetes_plus`, random_state = 42. Test se usa una sola vez, al final de cada fase.
- Se excluyen antes de partir los casos sin T o sin confusores con < 1% de faltantes
  (excluir no ajusta nada, así que no filtra información).
- Todo lo que aprende de los datos (imputación, escalado, PCA) vive en un Pipeline que se
  ajusta solo con Train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TEST_SIZE = 0.20

Y = "hba1c"
Y_BIN = "prediabetes_plus"
T = "activo"

# Confusores (Z) del contrato de datos
Z_NUM = ["edad", "pir"]
Z_BIN = ["sexo_mujer", "nacido_eeuu", "seguro_salud", "ecv_previa", "artritis", "cancer"]
Z_CAT = ["etnia", "educacion", "estado_civil", "tabaquismo", "alcohol"]
Z = Z_NUM + Z_BIN + Z_CAT

# Variables con < 1% de faltantes: se excluyen los casos incompletos
COMPLETE_CASE = [T] + Z_BIN + ["educacion", "estado_civil", "tabaquismo"]

# Categoría de referencia de cada factor (la más frecuente o la de menor riesgo)
REFERENCIAS = {
    "etnia": "Blanco no hispano", "educacion": "3_Secundario", "estado_civil": "Casado/convive",
    "tabaquismo": "Nunca", "alcohol": "No bebe",
}

# Marcadores cardiometabólicos y de hábitos para el PCA
PCA_VARS = ["imc", "cintura", "peso", "pas", "pad", "col_total", "hdl", "log_pcr",
            "log_mvpa", "horas_sueno", "sedentario_min_dia", "edad"]


def analysis_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Casos completos en T y confusores de baja pérdida + transformaciones deterministas."""
    out = df.dropna(subset=COMPLETE_CASE).copy()
    out["alcohol"] = out["alcohol"].fillna("No informado")
    out["pir_faltante"] = out["pir"].isna().astype(int)
    out["log_pcr"] = np.log(out["pcr"])
    out["log_mvpa"] = np.log1p(out["mvpa_min"])
    return out


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partición única 80/20 estratificada por el target binario."""
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[Y_BIN], random_state=SEED)


def confounder_pipeline() -> ColumnTransformer:
    """Matriz de diseño de Z (+ indicador de faltante de pir). Se ajusta solo en Train.

    - pir: IterativeImputer condicionado a edad (MAR) + indicador `pir_faltante` (MNAR plausible)
    - categóricas: one-hot con la referencia de REFERENCIAS
    """
    cats = [[REFERENCIAS[c]] for c in Z_CAT]
    return ColumnTransformer([
        ("num", IterativeImputer(random_state=SEED, max_iter=20), Z_NUM),
        ("bin", "passthrough", Z_BIN + ["pir_faltante"]),
        ("cat", OneHotEncoder(drop=cats, sparse_output=False, handle_unknown="ignore"), Z_CAT),
    ], verbose_feature_names_out=False)


def design_matrix(train: pd.DataFrame, test: pd.DataFrame | None = None,
                  with_t: bool = True) -> tuple[pd.DataFrame, pd.DataFrame | None, ColumnTransformer]:
    """Ajusta el preprocesamiento en Train y lo aplica (sin reajustar) a Test."""
    ct = confounder_pipeline().set_output(transform="pandas")
    x_train = ct.fit_transform(train)
    x_test = ct.transform(test) if test is not None else None
    if with_t:
        x_train.insert(0, T, train[T].to_numpy())
        if x_test is not None:
            x_test.insert(0, T, test[T].to_numpy())
    return x_train, x_test, ct


def pca_pipeline(n_components: int | None = None) -> Pipeline:
    """Imputación por mediana → estandarización → PCA. Ajustar solo en Train."""
    return Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=SEED)),
    ])
