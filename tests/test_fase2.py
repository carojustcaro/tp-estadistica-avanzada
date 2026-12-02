"""Tests de Fase 2: partición, ausencia de fuga de datos y diagnósticos de regresión."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.build_dataset import RAW_DIR, build, cohort
from src.preprocessing import (
    PCA_VARS,
    Y_BIN,
    analysis_sample,
    design_matrix,
    pca_pipeline,
    split,
)
from src.regression import fit_ols, gauss_markov, influence_table, vif

hay_datos = (RAW_DIR / "P_DEMO.xpt").exists()


@pytest.fixture(scope="module")
def particion():
    # Se reconstruye desde los .xpt (en CI no existe data/processed)
    df = analysis_sample(cohort(build(), verbose=False))
    return df, *split(df)


# ------------------------------------------------------------------ partición y fuga


@pytest.mark.datos
@pytest.mark.skipif(not hay_datos, reason="Faltan los .xpt: python -m src.data_download")
class TestParticion:
    def test_tamanos_80_20(self, particion):
        df, tr, te = particion
        assert len(tr) + len(te) == len(df)
        assert len(te) / len(df) == pytest.approx(0.20, abs=0.005)

    def test_sin_solapamiento(self, particion):
        _, tr, te = particion
        assert tr.index.intersection(te.index).empty

    def test_estratificada(self, particion):
        _, tr, te = particion
        assert tr[Y_BIN].mean() == pytest.approx(te[Y_BIN].mean(), abs=0.01)

    def test_reproducible(self, particion):
        df, tr, _ = particion
        tr2, _ = split(df)
        assert tr.index.equals(tr2.index)

    def test_diseno_de_train_no_depende_de_test(self, particion):
        """Si el preprocesamiento mirara Test, la matriz de Train cambiaría al pasarle Test."""
        _, tr, te = particion
        solo_train, _, _ = design_matrix(tr)
        con_test, x_te, _ = design_matrix(tr, te)
        pd.testing.assert_frame_equal(solo_train, con_test)
        assert not x_te.isna().any().any()

    def test_pca_no_cambia_si_test_se_altera(self, particion):
        _, tr, te = particion
        p = pca_pipeline().fit(tr[PCA_VARS])
        comp = p.named_steps["pca"].components_.copy()
        te_alterado = te[PCA_VARS] * 100  # Test absurdo: no debe afectar lo aprendido en Train
        p.transform(te_alterado)
        np.testing.assert_array_equal(comp, p.named_steps["pca"].components_)


# ------------------------------------------------------------------ diagnósticos con datos simulados


def _datos(n=800, hetero=False, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    sd = np.exp(x["x1"]) if hetero else 1.0
    y = pd.Series(1 + 2 * x["x1"] - x["x2"] + rng.normal(size=n) * sd)
    return x, y


def test_breusch_pagan_no_rechaza_con_varianza_constante():
    x, y = _datos()
    assert gauss_markov(fit_ols(x, y))["p_BP"] > 0.01


def test_breusch_pagan_rechaza_con_heterocedasticidad():
    x, y = _datos(hetero=True)
    gm = gauss_markov(fit_ols(x, y))
    assert gm["p_BP"] < 0.001 and gm["p_White"] < 0.001


def test_vif_cercano_a_1_si_ortogonales_y_alto_si_colineales():
    x, _ = _datos()
    assert vif(x).max() < 1.1
    x["x3"] = x["x1"] + np.random.default_rng(1).normal(scale=0.1, size=len(x))
    assert vif(x)["x3"] > 10


def test_influencia_detecta_punto_plantado():
    x, y = _datos()
    x.loc[0, "x1"], y.loc[0] = 6.0, -30.0  # alto leverage y residuo enorme
    tab = influence_table(fit_ols(x, y))
    assert tab.loc[0, "outlier_y"] and tab.loc[0, "leverage_alto"] and tab.loc[0, "cook_05"]
    assert tab["cook"].idxmax() == 0
