"""Fase 1 · Contrastes de hipótesis.

Cada función devuelve todo lo que la consigna pide reportar: estadístico, p-valor exacto,
IC 95% de la diferencia y tamaño del efecto, más una medida de potencia.

- `describe_shape`: asimetría y curtosis (con N grande se evalúa la normalidad por forma,
  no con Shapiro-Wilk, que rechaza ante desvíos irrelevantes para el TCL).
- `two_sample_test`: Welch t (no asume varianzas iguales) + Levene + Mann-Whitney como
  chequeo robusto + d de Cohen / g de Hedges + efecto mínimo detectable con potencia 80%.
- `chi2_independence`: χ² de independencia + V de Cramér + residuos estandarizados.
- `one_way_anova`: Levene → ANOVA clásico / Welch / Kruskal-Wallis con tamaños de efecto.
- `games_howell`: post-hoc sin supuesto de varianzas iguales.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.power import TTestIndPower

ALPHA = 0.05


def describe_shape(x: pd.Series) -> pd.Series:
    """Resumen de forma: el supuesto de normalidad se considera razonable si |asimetría| <= 1."""
    x = pd.Series(x).dropna()
    return pd.Series({
        "n": len(x), "media": x.mean(), "de": x.std(ddof=1), "mediana": x.median(),
        "asimetria": stats.skew(x), "curtosis_exceso": stats.kurtosis(x),
    })


def two_sample_test(a: pd.Series, b: pd.Series, alpha: float = ALPHA, power: float = 0.80) -> pd.Series:
    """Compara las medias de dos grupos independientes (a − b).

    IC de Welch: (ā − b̄) ± t_{gl*, 1−α/2} · sqrt(s²_a/n_a + s²_b/n_b),
    con gl* de Welch-Satterthwaite.
    """
    a, b = pd.Series(a).dropna().to_numpy(), pd.Series(b).dropna().to_numpy()
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()

    se = np.sqrt(va / na + vb / nb)
    df_welch = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t_crit = stats.t.ppf(1 - alpha / 2, df_welch)
    welch = stats.ttest_ind(a, b, equal_var=False)

    sd_pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    d = diff / sd_pooled
    g = d * (1 - 3 / (4 * (na + nb) - 9))  # corrección de Hedges por sesgo en muestras chicas

    levene = stats.levene(a, b, center="median")  # Brown-Forsythe: robusto a colas pesadas
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    # Correlación biserial de rangos: > 0 si `a` tiende a tomar valores mayores que `b`
    r_rb = 2 * mw.statistic / (na * nb) - 1

    mde = TTestIndPower().solve_power(nobs1=na, ratio=nb / na, alpha=alpha, power=power)

    return pd.Series({
        "n_a": na, "media_a": a.mean(), "de_a": np.sqrt(va),
        "n_b": nb, "media_b": b.mean(), "de_b": np.sqrt(vb),
        "diferencia": diff, "ic95_inf": diff - t_crit * se, "ic95_sup": diff + t_crit * se,
        "t_welch": welch.statistic, "gl_welch": df_welch, "p_welch": welch.pvalue,
        "d_cohen": d, "g_hedges": g,
        "levene_W": levene.statistic, "p_levene": levene.pvalue,
        "U_mann_whitney": mw.statistic, "p_mann_whitney": mw.pvalue, "r_biserial_rangos": r_rb,
        "d_min_detectable_80": mde,
    })


def one_way_anova(df: pd.DataFrame, y: str, group: str) -> dict:
    """ANOVA de un factor con diagnóstico de supuestos y sus alternativas.

    Devuelve: forma por grupo, Levene (Brown-Forsythe), ANOVA clásico (F, η²),
    ANOVA de Welch (no asume varianzas iguales, ω²) y Kruskal-Wallis (rangos, ε²).
    """
    d = df[[y, group]].dropna()
    groups = {k: v[y].to_numpy() for k, v in d.groupby(group)}
    samples = list(groups.values())
    n, k = len(d), len(groups)

    forma = pd.DataFrame({g: describe_shape(x) for g, x in groups.items()}).T

    levene = stats.levene(*samples, center="median")
    f_clasico = stats.f_oneway(*samples)
    grand = d[y].mean()
    ss_between = sum(len(x) * (x.mean() - grand) ** 2 for x in samples)
    ss_total = ((d[y] - grand) ** 2).sum()
    eta2 = ss_between / ss_total
    ms_within = (ss_total - ss_between) / (n - k)
    omega2 = (ss_between - (k - 1) * ms_within) / (ss_total + ms_within)

    welch = anova_oneway(d[y], d[group], use_var="unequal", welch_correction=True)
    kruskal = stats.kruskal(*samples)
    epsilon2 = (kruskal.statistic - k + 1) / (n - k)

    return {
        "forma": forma, "n": n, "k": k,
        "levene_W": levene.statistic, "p_levene": levene.pvalue,
        "F_clasico": f_clasico.statistic, "p_clasico": f_clasico.pvalue, "eta2": eta2, "omega2": omega2,
        "F_welch": welch.statistic, "gl_welch": (welch.df_num, welch.df_denom), "p_welch": welch.pvalue,
        "H_kruskal": kruskal.statistic, "p_kruskal": kruskal.pvalue, "epsilon2": epsilon2,
    }


def games_howell(df: pd.DataFrame, y: str, group: str, alpha: float = ALPHA) -> pd.DataFrame:
    """Comparaciones post-hoc de Games-Howell.

    No asume varianzas iguales ni tamaños iguales (a diferencia de Tukey HSD). Para cada par:
    t = (ȳ_i − ȳ_j) / sqrt(s²_i/n_i + s²_j/n_j), gl de Welch, y el p-valor sale de la
    distribución del rango estudentizado con q = |t|·√2, que controla el error por familia.
    """
    d = df[[y, group]].dropna()
    g = d.groupby(group)[y]
    mean, var, cnt = g.mean(), g.var(ddof=1), g.count()
    k = len(mean)
    rows = []
    names = list(mean.index)
    for i in range(k):
        for j in range(i + 1, k):
            a, b = names[i], names[j]
            vi, vj = var[a] / cnt[a], var[b] / cnt[b]
            se = np.sqrt(vi + vj)
            dfw = (vi + vj) ** 2 / (vi**2 / (cnt[a] - 1) + vj**2 / (cnt[b] - 1))
            diff = mean[a] - mean[b]
            q = abs(diff) / se * np.sqrt(2)
            p = stats.studentized_range.sf(q, k, dfw)
            q_crit = stats.studentized_range.ppf(1 - alpha, k, dfw)
            half = q_crit / np.sqrt(2) * se
            rows.append({"grupo_a": a, "grupo_b": b, "diferencia": diff,
                         "ic_inf": diff - half, "ic_sup": diff + half, "gl": dfw, "p_ajustado": min(p, 1.0)})
    out = pd.DataFrame(rows)
    out["significativo"] = out["p_ajustado"] < alpha
    return out


def chi2_independence(x: pd.Series, y: pd.Series) -> dict:
    """χ² de independencia entre dos variables categóricas."""
    table = pd.crosstab(x, y)
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    cramer_v = np.sqrt(chi2 / (n * k))
    expected = pd.DataFrame(expected, index=table.index, columns=table.columns)
    # Residuos estandarizados ajustados: |r| > 2 señala las celdas que explican el rechazo
    row_p = table.sum(axis=1).to_numpy()[:, None] / n
    col_p = table.sum(axis=0).to_numpy()[None, :] / n
    adj_resid = (table - expected) / np.sqrt(expected * (1 - row_p) * (1 - col_p))
    return {
        "tabla": table, "esperadas": expected, "residuos_ajustados": adj_resid,
        "chi2": chi2, "gl": dof, "p": p, "v_cramer": cramer_v, "n": int(n),
        "min_esperada": float(expected.to_numpy().min()),
    }
