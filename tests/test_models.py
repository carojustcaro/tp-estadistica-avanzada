"""Tests de Fase 3: contrato de features, preprocesamiento y métricas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.models import (
    BIN_FEATURES,
    CAT_FEATURES,
    FEATURES,
    NUM_FEATURES,
    ccp_path,
    evaluate_metrics,
    expected_calibration_error,
    fit_unpruned_tree,
    preprocessor,
)
from src.preprocessing import REFERENCIAS


def _fake(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Datos sintéticos con el mismo esquema de columnas que la cohorte real."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in NUM_FEATURES})
    for c in BIN_FEATURES:
        df[c] = rng.integers(0, 2, n).astype(float)
    for c in CAT_FEATURES:
        df[c] = rng.choice([REFERENCIAS[c], "otra_a", "otra_b"], n)
    df.loc[rng.random(n) < 0.1, "cintura"] = np.nan  # faltantes para la imputación
    logit = 1.2 * df["edad"] - 0.8 * df["hdl"]
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return df, y


def test_features_sin_fuga_ni_redundancia():
    prohibidas = {"hba1c", "prediabetes_plus", "dx_prediabetes", "test_glucosa_3a", "imc", "peso"}
    assert not prohibidas & set(FEATURES)
    assert len(FEATURES) == len(set(FEATURES))


def test_preprocessor_sin_nan_y_con_referencias_excluidas():
    x, _ = _fake()
    out = preprocessor().set_output(transform="pandas").fit_transform(x)
    assert not out.isna().any().any()
    for c in CAT_FEATURES:
        assert f"{c}_{REFERENCIAS[c]}" not in out.columns
        assert f"{c}_otra_a" in out.columns


def test_arbol_sin_podar_sobreajusta():
    x, y = _fake(seed=1)
    xt, yt = _fake(seed=2)
    tree = fit_unpruned_tree(x, y)
    auc_train = roc_auc_score(y, tree.predict_proba(x)[:, 1])
    auc_test = roc_auc_score(yt, tree.predict_proba(xt)[:, 1])
    assert auc_train == pytest.approx(1.0) and auc_test < auc_train - 0.15


def test_camino_de_poda_creciente():
    x, y = _fake()
    alphas = ccp_path(x, y)
    assert (alphas >= 0).all() and (np.diff(alphas) >= 0).all()


def test_ece_perfecto_y_descalibrado():
    rng = np.random.default_rng(3)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.full_like(p, 0.9)) == pytest.approx(0.4, abs=0.02)


def test_metricas_de_un_clasificador_perfecto():
    class Perfecto:
        def predict_proba(self, x):
            return np.column_stack([1 - x["s"], x["s"]])

    y = pd.Series([0, 0, 1, 1])
    m = evaluate_metrics(Perfecto(), pd.DataFrame({"s": [0.1, 0.2, 0.8, 0.9]}), y)
    assert m["ROC_AUC"] == 1 and m["F1"] == 1 and m["Brier"] == pytest.approx(0.025)
