"""Tests de la auditoría de faltantes con datos simulados de mecanismo conocido."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.missing import _em_mvn, little_mcar_test, missing_table, missingness_model

RNG_SEED = 42


def _mvn(n: int = 2000, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.4], [0.3, 0.4, 1.0]])
    x = rng.multivariate_normal([0, 0, 0], cov, size=n)
    return pd.DataFrame(x, columns=["a", "b", "c"])


def test_em_sin_faltantes_coincide_con_mle():
    df = _mvn()
    mu, sigma = _em_mvn(df.to_numpy())
    np.testing.assert_allclose(mu, df.mean().to_numpy(), atol=1e-8)
    np.testing.assert_allclose(sigma, df.cov(ddof=0).to_numpy(), atol=1e-8)


def test_little_no_rechaza_bajo_mcar():
    df = _mvn()
    rng = np.random.default_rng(1)
    df.loc[rng.random(len(df)) < 0.2, "b"] = np.nan  # faltante independiente de todo
    df.loc[rng.random(len(df)) < 0.1, "c"] = np.nan
    assert little_mcar_test(df).p_value > 0.01


def test_little_rechaza_bajo_mar():
    df = _mvn()
    df.loc[df["a"] > 0.5, "b"] = np.nan  # falta b cuando a es alto
    assert little_mcar_test(df).p_value < 0.001


def test_missingness_model_detecta_predictor_del_faltante():
    df = _mvn()
    # MAR probabilístico: P(falta b) = logistic(1.5 a). Un umbral determinista separaría
    # perfectamente las clases y el logit no convergería (OR infinito).
    rng = np.random.default_rng(2)
    p_falta = 1 / (1 + np.exp(-1.5 * df["a"]))
    df.loc[rng.random(len(df)) < p_falta, "b"] = np.nan
    res = missingness_model(df, "b", ["a", "c"])
    assert res.loc["a", "OR"] > 1 and res.loc["a", "p"] < 0.001
    assert res.attrs["llr_pvalue"] < 0.001


def test_missing_table_solo_lista_columnas_con_faltantes():
    df = pd.DataFrame({"x": [1, np.nan, 3, 4], "y": [1, 2, 3, 4]})
    t = missing_table(df)
    assert list(t.index) == ["x"]
    assert t.loc["x", "pct"] == pytest.approx(25.0)
