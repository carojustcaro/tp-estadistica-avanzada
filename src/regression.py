"""Fase 2 · Modelo lineal de referencia y auditoría de supuestos de Gauss-Markov.

- `fit_ols`: MCO con constante (statsmodels), errores clásicos o robustos HC3.
- `gauss_markov`: homocedasticidad (Breusch-Pagan y forma especial de White), normalidad de
  residuos (Jarque-Bera, asimetría, curtosis), independencia (Durbin-Watson) y número de condición.
- `influence_table`: residuos estudentizados externos, leverage y distancia de Cook con sus umbrales.
- `vif`: factores de inflación de varianza.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera


def fit_ols(x: pd.DataFrame, y: pd.Series, cov_type: str = "nonrobust"):
    """MCO: y = β0 + Xβ + ε. cov_type='HC3' da errores robustos a heterocedasticidad."""
    return sm.OLS(y.to_numpy(), sm.add_constant(x, has_constant="add")).fit(cov_type=cov_type)


def gauss_markov(res) -> pd.Series:
    """Tests formales de los supuestos sobre los residuos de un modelo MCO ajustado."""
    resid, fitted, exog = res.resid, res.fittedvalues, res.model.exog
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, exog)
    # Forma especial de White: e² sobre ŷ y ŷ² (evita la explosión de términos con 26 regresores)
    aux = sm.OLS(resid**2, sm.add_constant(np.column_stack([fitted, fitted**2]))).fit()
    white_lm = len(resid) * aux.rsquared
    white_p = stats.chi2.sf(white_lm, 2)
    jb, jb_p, skew, kurt = jarque_bera(resid)
    return pd.Series({
        "R2": res.rsquared, "R2_ajustado": res.rsquared_adj, "F": res.fvalue, "p_F": res.f_pvalue,
        "BP_LM": bp_lm, "p_BP": bp_p, "White_LM": white_lm, "p_White": white_p,
        "JB": jb, "p_JB": jb_p, "asimetria_resid": skew, "curtosis_resid": kurt,
        "durbin_watson": durbin_watson(resid), "numero_condicion": np.linalg.cond(exog),
    })


def influence_table(res) -> pd.DataFrame:
    """Diagnóstico de observaciones extremas.

    - Outlier de respuesta: |r_i| > 3 (residuo estudentizado externamente).
    - Leverage alto: h_ii > 2(p+1)/n.
    - Influyente: D_i > 4/n (alerta) o D_i > 0,5 (influencia fuerte).
    """
    infl = OLSInfluence(res)
    n, k = res.model.exog.shape  # k = p + 1 (incluye la constante)
    out = pd.DataFrame({
        "resid_estud": infl.resid_studentized_external,
        "leverage": infl.hat_matrix_diag,
        "cook": infl.cooks_distance[0],
    })
    out["outlier_y"] = out["resid_estud"].abs() > 3
    out["leverage_alto"] = out["leverage"] > 2 * k / n
    out["cook_4n"] = out["cook"] > 4 / n
    out["cook_05"] = out["cook"] > 0.5
    out.attrs.update(n=n, k=k, umbral_leverage=2 * k / n, umbral_cook=4 / n)
    return out


def vif(x: pd.DataFrame) -> pd.Series:
    """VIF_j = 1 / (1 − R²_j). Se calcula con constante para que sea correcto."""
    xc = sm.add_constant(x.astype(float), has_constant="add").to_numpy()
    vals = [variance_inflation_factor(xc, i + 1) for i in range(x.shape[1])]
    return pd.Series(vals, index=x.columns).sort_values(ascending=False)


def coef_table(res, names: list[str] | None = None) -> pd.DataFrame:
    """Coeficientes con IC 95% y p-valor."""
    ci = np.asarray(res.conf_int())
    out = pd.DataFrame({
        "coef": np.asarray(res.params), "ee": np.asarray(res.bse), "ic_inf": ci[:, 0], "ic_sup": ci[:, 1],
        "t": np.asarray(res.tvalues), "p": np.asarray(res.pvalues),
    }, index=names or list(res.model.exog_names))
    return out
