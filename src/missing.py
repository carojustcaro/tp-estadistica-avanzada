"""Fase 1 · Auditoría de datos faltantes.

Objetivo: clasificar el mecanismo de pérdida de cada variable (MCAR / MAR / MNAR) y
justificar la estrategia de imputación.

Herramientas:
- `missing_table`: porcentaje de faltantes y patrones.
- `little_mcar_test`: test de Little (1988). H0: los datos faltan completamente al azar (MCAR).
  Estimación de μ y Σ por EM bajo normalidad multivariada.
- `missingness_model`: regresión logística del indicador de faltante sobre variables
  observadas. Si alguna predice el faltante, se descarta MCAR y el mecanismo es al menos MAR.
- `outcome_by_missing`: compara Y entre casos con y sin faltante (¿el faltante es informativo?).

MNAR no se puede testear con los datos observados (depende del valor no observado):
se argumenta desde el dominio y se aborda con análisis de sensibilidad.

Uso:
    python -m src.missing
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from src.build_dataset import OUT_PATH

# Variables numéricas para el test de Little (transformadas para acercarlas a la normal)
LITTLE_VARS = ["edad", "hba1c", "pir", "pas", "imc", "cintura", "log_pcr", "hdl", "col_total",
               "log_mvpa", "horas_sueno"]


# --------------------------------------------------------------------------- descriptivo


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Cantidad y porcentaje de faltantes por variable (solo las que tienen alguno)."""
    n = df.isna().sum()
    out = pd.DataFrame({"n_faltantes": n, "pct": (n / len(df) * 100).round(2)})
    return out[out.n_faltantes > 0].sort_values("pct", ascending=False)


def missing_patterns(df: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Patrones de faltantes más frecuentes (1 = falta)."""
    pat = df.isna().astype(int)
    cols = pat.columns[pat.any()]
    counts = pat[cols].value_counts().head(top).rename("n").reset_index()
    return counts


# --------------------------------------------------------------------------- test de Little


@dataclass
class LittleResult:
    chi2: float
    df: int
    p_value: float
    n_patterns: int
    mu: np.ndarray
    sigma: np.ndarray

    def __str__(self) -> str:
        return (f"Little MCAR: chi2 = {self.chi2:.1f}, gl = {self.df}, p = {self.p_value:.3g} "
                f"({self.n_patterns} patrones)")


def _em_mvn(x: np.ndarray, max_iter: int = 500, tol: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Estimación de máxima verosimilitud de μ y Σ con datos faltantes (algoritmo EM)."""
    n, p = x.shape
    miss = np.isnan(x)
    mu = np.nanmean(x, axis=0)
    sigma = np.diag(np.nanvar(x, axis=0))
    patterns, inverse = np.unique(miss, axis=0, return_inverse=True)
    inverse = inverse.ravel()

    for _ in range(max_iter):
        sum_x = np.zeros(p)
        sum_xx = np.zeros((p, p))
        for k, pattern in enumerate(patterns):
            rows = x[inverse == k]
            o, m = ~pattern, pattern
            xo = rows[:, o]
            filled = np.empty_like(rows)
            filled[:, o] = xo
            c = np.zeros((p, p))
            if m.any():
                s_oo_inv = np.linalg.inv(sigma[np.ix_(o, o)])
                b = sigma[np.ix_(m, o)] @ s_oo_inv
                filled[:, m] = mu[m] + (xo - mu[o]) @ b.T
                c[np.ix_(m, m)] = sigma[np.ix_(m, m)] - b @ sigma[np.ix_(o, m)]
            sum_x += filled.sum(axis=0)
            sum_xx += filled.T @ filled + len(rows) * c
        mu_new = sum_x / n
        sigma_new = sum_xx / n - np.outer(mu_new, mu_new)
        converged = np.max(np.abs(mu_new - mu)) < tol and np.max(np.abs(sigma_new - sigma)) < tol
        mu, sigma = mu_new, sigma_new
        if converged:
            break
    return mu, sigma


def little_mcar_test(data: pd.DataFrame) -> LittleResult:
    """Test de Little (1988) para MCAR sobre variables numéricas.

    d² = Σ_j n_j (ȳ_j − μ_j)ᵀ Σ_jj⁻¹ (ȳ_j − μ_j)  ~  χ²(Σ_j p_j − p)
    donde j recorre los patrones de faltantes y p_j es la cantidad de variables observadas.
    """
    x = data.to_numpy(dtype=float)
    # estandarizar mejora el condicionamiento numérico; no cambia el estadístico
    x = (x - np.nanmean(x, axis=0)) / np.nanstd(x, axis=0)
    x = x[~np.isnan(x).all(axis=1)]
    p = x.shape[1]
    mu, sigma = _em_mvn(x)

    miss = np.isnan(x)
    patterns, inverse = np.unique(miss, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    d2, df = 0.0, 0
    for k, pattern in enumerate(patterns):
        o = ~pattern
        rows = x[inverse == k][:, o]
        diff = rows.mean(axis=0) - mu[o]
        d2 += len(rows) * diff @ np.linalg.solve(sigma[np.ix_(o, o)], diff)
        df += int(o.sum())
    df -= p
    return LittleResult(d2, df, float(stats.chi2.sf(d2, df)), len(patterns), mu, sigma)


# --------------------------------------------------------------------------- MAR


def missingness_model(df: pd.DataFrame, var: str, predictors: list[str]) -> pd.DataFrame:
    """Logit de P(var es faltante | predictores observados). Devuelve OR con IC 95%."""
    d = df[predictors].copy()
    d["falta"] = df[var].isna().astype(int)
    d = d.dropna()
    terms = [f"C({c})" if d[c].dtype == object else c for c in predictors]
    fit = smf.logit(f"falta ~ {' + '.join(terms)}", data=d).fit(disp=False)
    ci = fit.conf_int()
    out = pd.DataFrame({
        "OR": np.exp(fit.params),
        "IC95_inf": np.exp(ci[0]),
        "IC95_sup": np.exp(ci[1]),
        "p": fit.pvalues,
    }).drop(index="Intercept")
    out.attrs["llr_pvalue"] = fit.llr_pvalue  # test global: ¿algún predictor explica el faltante?
    out.attrs["n"] = int(fit.nobs)
    return out


def outcome_by_missing(df: pd.DataFrame, var: str, outcome: str = "hba1c") -> pd.Series:
    """Compara el resultado entre casos con y sin faltante en `var` (Welch t)."""
    falta = df[var].isna()
    a, b = df.loc[falta, outcome].dropna(), df.loc[~falta, outcome].dropna()
    t = stats.ttest_ind(a, b, equal_var=False)
    return pd.Series({
        "n_falta": len(a), "media_falta": a.mean(),
        "n_obs": len(b), "media_obs": b.mean(),
        "dif": a.mean() - b.mean(), "t": t.statistic, "p": t.pvalue,
    })


# --------------------------------------------------------------------------- CLI


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_pcr"] = np.log(df["pcr"])
    df["log_mvpa"] = np.log1p(df["mvpa_min"])
    return df


def main() -> None:
    df = prepare(pd.read_csv(OUT_PATH, index_col="SEQN"))
    pd.set_option("display.width", 140)

    print("1) Faltantes por variable\n", missing_table(df).to_string(), sep="")
    print("\n2) Patrones más frecuentes\n", missing_patterns(df[LITTLE_VARS + ["alcohol"]]).to_string(),
          sep="")

    print("\n3)", little_mcar_test(df[LITTLE_VARS]))

    preds = ["edad", "sexo_mujer", "etnia", "educacion", "nacido_eeuu", "activo"]
    for var in ["pir", "pas", "alcohol"]:
        res = missingness_model(df, var, preds)
        print(f"\n4) ¿Qué predice que falte `{var}`? (n = {res.attrs['n']}, "
              f"LR global p = {res.attrs['llr_pvalue']:.3g})")
        print(res[res.p < 0.05].round(3).to_string() or "   ningún predictor con p < 0.05")
        print("   Y según faltante:", outcome_by_missing(df, var).round(3).to_dict())


if __name__ == "__main__":
    main()
