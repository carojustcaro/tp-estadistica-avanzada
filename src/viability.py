"""Chequeo de viabilidad de la cohorte (Sprint 0).

Verifica antes de modelar: tamaño muestral, faltantes, balance de T, distribución de Y,
soporte común (positividad) y fricciones esperadas (colas pesadas, colinealidad).

Uso:
    python -m src.viability
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.build_dataset import OUT_PATH

Z_NUM = ["edad", "sexo_mujer", "pir", "nacido_eeuu", "seguro_salud", "ecv_previa", "artritis", "cancer"]
Z_CAT = ["etnia", "educacion", "estado_civil", "tabaquismo", "alcohol"]


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> None:
    df = pd.read_csv(OUT_PATH, index_col="SEQN")

    section("1. Faltantes (%)")
    miss = df.isna().mean().mul(100).round(1).sort_values(ascending=False)
    print(miss[miss > 0].to_string())

    section("2. Tratamiento T (MVPA >= 150 min/sem)")
    print(df["activo"].value_counts(dropna=False).rename({1.0: "activo", 0.0: "inactivo"}).to_string())
    print(f"Mediana MVPA: {df['mvpa_min'].median():.0f} min/sem | % con 0 min: "
          f"{(df['mvpa_min'] == 0).mean() * 100:.1f}%")

    section("3. Resultado Y (HbA1c)")
    y = df["hba1c"]
    print(y.describe().round(2).to_string())
    print(f"Asimetría: {stats.skew(y):.2f} | Curtosis exceso: {stats.kurtosis(y):.2f}")
    print(f"Prediabetes+ (HbA1c >= 5.7): {df['prediabetes_plus'].mean() * 100:.1f}%")
    print(f"Diabetes no diagnosticada (>= 6.5): {(y >= 6.5).mean() * 100:.1f}%")

    section("4. Diferencia ingenua en Y por T")
    g = df.dropna(subset=["activo"]).groupby("activo")["hba1c"]
    print(g.agg(["count", "mean", "std"]).round(3).to_string())
    a, i = g.get_group(1.0), g.get_group(0.0)
    t = stats.ttest_ind(a, i, equal_var=False)
    d = (a.mean() - i.mean()) / np.sqrt((a.var() + i.var()) / 2)
    print(f"Welch t = {t.statistic:.2f}, p = {t.pvalue:.2g}, d de Cohen = {d:.3f}")

    section("5. Desbalance de confusores (SMD, activos vs inactivos)")
    sub = df.dropna(subset=["activo"])
    X = pd.get_dummies(sub[Z_NUM + Z_CAT], columns=Z_CAT, drop_first=False, dtype=float)
    smd = {}
    for c in X.columns:
        x1, x0 = X.loc[sub["activo"] == 1, c], X.loc[sub["activo"] == 0, c]
        sd = np.sqrt((x1.var() + x0.var()) / 2)
        smd[c] = (x1.mean() - x0.mean()) / sd if sd > 0 else 0
    smd = pd.Series(smd).abs().sort_values(ascending=False)
    print(smd.head(10).round(3).to_string())
    print(f"Confusores con |SMD| > 0.1: {(smd > 0.1).sum()} de {len(smd)}")

    section("6. Soporte común (propensity score, casos completos)")
    cc = pd.concat([X, sub["activo"]], axis=1).dropna()
    Xs = StandardScaler().fit_transform(cc.drop(columns="activo"))
    ps = LogisticRegression(max_iter=2000).fit(Xs, cc["activo"]).predict_proba(Xs)[:, 1]
    cc = cc.assign(ps=ps)
    print(f"Casos completos: {len(cc)}")
    print(cc.groupby("activo")["ps"].describe().round(3).to_string())
    lo = max(cc.loc[cc.activo == 1, "ps"].min(), cc.loc[cc.activo == 0, "ps"].min())
    hi = min(cc.loc[cc.activo == 1, "ps"].max(), cc.loc[cc.activo == 0, "ps"].max())
    inside = cc["ps"].between(lo, hi).mean() * 100
    print(f"Región de soporte común: [{lo:.3f}, {hi:.3f}] -> {inside:.1f}% de los casos dentro")
    print(f"Casos con ps < 0.05 o > 0.95: {((cc.ps < .05) | (cc.ps > .95)).sum()}")

    section("7. Fricciones: colas pesadas y colinealidad")
    for c in ["pcr", "mvpa_min", "pir", "imc", "pas", "hdl"]:
        s = df[c].dropna()
        print(f"{c:10s} asimetría = {stats.skew(s):6.2f}  curtosis = {stats.kurtosis(s):7.2f}")
    m = df[["peso", "imc", "cintura", "edad"]].dropna()
    m = m.assign(const=1.0)
    vif = {c: variance_inflation_factor(m.values, i) for i, c in enumerate(m.columns) if c != "const"}
    print("VIF (peso, imc, cintura, edad):", {k: round(v, 1) for k, v in vif.items()})

    section("8. Grupos para ANOVA (HbA1c)")
    for c in ["etnia", "educacion"]:
        print(df.groupby(c)["hba1c"].agg(["count", "mean", "std"]).round(3).to_string(), "\n")

    section("9. Colisionadores candidatos vs T e Y")
    for c in ["test_glucosa_3a", "dx_prediabetes"]:
        tab = df.groupby(c)[["activo", "hba1c"]].mean().round(3)
        print(f"{c}:\n{tab.to_string()}\n")


if __name__ == "__main__":
    main()
