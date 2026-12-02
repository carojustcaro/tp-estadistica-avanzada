"""Tests de los contrastes contra resultados conocidos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.inference import (
    chi2_independence,
    describe_shape,
    games_howell,
    one_way_anova,
    two_sample_test,
)


@pytest.fixture
def grupos():
    rng = np.random.default_rng(42)
    return rng.normal(10.5, 2, 400), rng.normal(10.0, 3, 600)


def test_welch_coincide_con_scipy(grupos):
    a, b = grupos
    r = two_sample_test(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert r["t_welch"] == pytest.approx(ref.statistic)
    assert r["p_welch"] == pytest.approx(ref.pvalue)


def test_ic95_contiene_la_diferencia_y_es_coherente_con_p(grupos):
    a, b = grupos
    r = two_sample_test(a, b)
    assert r["ic95_inf"] < r["diferencia"] < r["ic95_sup"]
    excluye_cero = r["ic95_inf"] > 0 or r["ic95_sup"] < 0
    assert excluye_cero == (r["p_welch"] < 0.05)


def test_cohen_d_de_grupos_identicos_desplazados():
    a = np.array([1.0, 2, 3, 4, 5])
    r = two_sample_test(a + 1, a)
    assert r["d_cohen"] == pytest.approx(1 / a.std(ddof=1))


def test_levene_detecta_varianzas_distintas(grupos):
    a, b = grupos
    assert two_sample_test(a, b)["p_levene"] < 0.05


def test_chi2_coincide_con_scipy_y_v_en_rango():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.choice(["a", "b", "c"], 500))
    y = pd.Series(np.where(x == "a", rng.random(500) < 0.7, rng.random(500) < 0.4))
    res = chi2_independence(x, y)
    ref = stats.chi2_contingency(pd.crosstab(x, y), correction=False)
    assert res["chi2"] == pytest.approx(ref[0])
    assert 0 < res["v_cramer"] <= 1
    assert res["p"] < 0.05


def test_describe_shape_normal_es_simetrica():
    x = np.random.default_rng(1).normal(size=5000)
    s = describe_shape(x)
    assert abs(s["asimetria"]) < 0.1 and abs(s["curtosis_exceso"]) < 0.2


@pytest.fixture
def tres_grupos():
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "y": np.concatenate([rng.normal(0, 1, 300), rng.normal(0.3, 2, 200), rng.normal(0, 1, 250)]),
        "g": ["a"] * 300 + ["b"] * 200 + ["c"] * 250,
    })


def test_anova_coincide_con_scipy(tres_grupos):
    res = one_way_anova(tres_grupos, "y", "g")
    samples = [v["y"] for _, v in tres_grupos.groupby("g")]
    assert res["F_clasico"] == pytest.approx(stats.f_oneway(*samples).statistic)
    assert res["H_kruskal"] == pytest.approx(stats.kruskal(*samples).statistic)
    assert 0 <= res["eta2"] <= 1 and res["omega2"] <= res["eta2"]


def test_anova_levene_detecta_heterocedasticidad(tres_grupos):
    assert one_way_anova(tres_grupos, "y", "g")["p_levene"] < 0.05


def test_games_howell_con_dos_grupos_equivale_a_welch():
    # Con k = 2, q = |t|·√2 sobre el rango estudentizado reproduce el p bilateral de Welch
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"y": np.r_[rng.normal(0, 1, 100), rng.normal(0.4, 2, 80)],
                       "g": ["a"] * 100 + ["b"] * 80})
    gh = games_howell(df, "y", "g")
    ref = stats.ttest_ind(df.y[df.g == "a"], df.y[df.g == "b"], equal_var=False)
    assert gh.loc[0, "p_ajustado"] == pytest.approx(ref.pvalue, rel=1e-3)


def test_games_howell_cantidad_de_pares(tres_grupos):
    gh = games_howell(tres_grupos, "y", "g")
    assert len(gh) == 3
    assert (gh["ic_inf"] < gh["diferencia"]).all() and (gh["diferencia"] < gh["ic_sup"]).all()
