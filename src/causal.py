"""Fase 4 · Inferencia causal: efecto de la actividad física (T) sobre la HbA1c (Y).

Flujo:
1. DAG estructural (`causal_graph`) con confusores Z, mediador M (cintura), colisionador C
   (diagnóstico previo de prediabetes) y un confusor no observado U.
2. Identificación por criterio backdoor con DoWhy (`fit_dowhy`): el conjunto de ajuste debe
   ser Z, sin M ni C.
3. Estimación del ATE: ingenuo (Y ~ T), regresión backdoor e IPW (con IC bootstrap).
4. Trampas: ajustar por el mediador o por el colisionador (`adjustment_traps`).
5. Refutaciones (`refutations`) y sensibilidad a un confusor no observado.
6. Double ML y CATE con EconML (`fit_dml`), y dosis-respuesta con T continuo.

La estimación causal usa la muestra analítica completa (no hay evaluación predictiva que
proteger): la imputación de `pir` se ajusta sobre toda la muestra.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from src.preprocessing import SEED, T, Y, design_matrix

M = "cintura"          # mediador: adiposidad central
C = "dx_prediabetes"   # colisionador: diagnóstico previo (T → C ← Y)
U = "U"                # confusor no observado (dieta crónica, genética, conciencia de salud)
EFFECT_MODIFIERS = ["edad", "sexo_mujer", "pir"]  # pre-tratamiento, para el CATE


def _safe(name: str) -> str:
    """Nombres de columna aptos para DoWhy/DOT (sin espacios ni símbolos)."""
    name = name.replace("<", "menos_").replace("+", "_mas")
    return re.sub(r"[^0-9a-zA-Z_áéíóúñÁÉÍÓÚÑ]", "_", name)


def causal_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Datos para DoWhy: Z (diseño de confusores), T, Y, M y C con nombres seguros.

    M y C se imputan con la mediana/moda solo para que el grafo tenga sus nodos observados:
    el estimador backdoor no los usa.
    """
    x, _, _ = design_matrix(df, with_t=False)
    x.columns = [_safe(c) for c in x.columns]
    z_cols = list(x.columns)
    data = x.copy()
    data[T] = df[T].astype(int).to_numpy()
    data[Y] = df[Y].to_numpy()
    data[M] = df[M].fillna(df[M].median()).to_numpy()
    data[C] = df[C].fillna(df[C].mode().iloc[0]).astype(int).to_numpy()
    return data, z_cols


def causal_graph(z_cols: list[str], include_u: bool = False) -> str:
    """DAG en formato DOT.

    Z → T, Z → Y (confusión) · T → Y (efecto directo) · T → M → Y (mediación por adiposidad)
    · T → C ← Y (colisionador) · [U → T, U → Y (confusor no observado)].

    Con `include_u=True` el efecto NO es identificable (U abre un camino trasero que no se
    puede bloquear). El grafo de trabajo omite U: es el supuesto de "no confusión no medida",
    cuya violación se evalúa con el análisis de sensibilidad (`unobserved_confounder`).
    """
    edges = [f"{z} -> {T}; {z} -> {Y};" for z in z_cols]
    edges += [f"{T} -> {Y};", f"{T} -> {M};", f"{M} -> {Y};", f"{T} -> {C};", f"{Y} -> {C};"]
    if include_u:
        edges += [f"{U} -> {T};", f"{U} -> {Y};"]
    return "digraph {" + " ".join(edges) + "}"


# ------------------------------------------------------------------ DoWhy


def fit_dowhy(data: pd.DataFrame, z_cols: list[str], include_u: bool = False):
    """Paso 1 (modelo) y 2 (identificación) del flujo de DoWhy."""
    from dowhy import CausalModel

    model = CausalModel(data=data, treatment=T, outcome=Y, graph=causal_graph(z_cols, include_u))
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    return model, estimand


def naive_effect(data: pd.DataFrame) -> pd.Series:
    r = sm.OLS(data[Y], sm.add_constant(data[[T]])).fit(cov_type="HC3")
    lo, hi = r.conf_int().loc[T]
    return pd.Series({"ate": r.params[T], "ic_inf": lo, "ic_sup": hi, "p": r.pvalues[T]})


def regression_effect(data: pd.DataFrame, adjust: list[str], cov_type: str = "HC3") -> pd.Series:
    """Coeficiente de T en Y ~ T + ajuste (errores HC3)."""
    r = sm.OLS(data[Y], sm.add_constant(data[[T] + adjust])).fit(cov_type=cov_type)
    lo, hi = r.conf_int().loc[T]
    return pd.Series({"ate": r.params[T], "ic_inf": lo, "ic_sup": hi, "p": r.pvalues[T], "n": int(r.nobs)})


def propensity(data: pd.DataFrame, z_cols: list[str]) -> np.ndarray:
    lr = LogisticRegression(max_iter=5000)
    zs = (data[z_cols] - data[z_cols].mean()) / data[z_cols].std(ddof=0).replace(0, 1)
    return lr.fit(zs, data[T]).predict_proba(zs)[:, 1]


def ipw_ate(t: np.ndarray, y: np.ndarray, ps: np.ndarray) -> float:
    """Estimador de Hájek (pesos normalizados): E[Y(1)] − E[Y(0)]."""
    w1, w0 = t / ps, (1 - t) / (1 - ps)
    return float((w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum())


def ipw_bootstrap(data: pd.DataFrame, z_cols: list[str], n_boot: int = 500) -> pd.Series:
    """IPW con IC percentil por bootstrap (re-estimando el propensity en cada réplica)."""
    rng = np.random.default_rng(SEED)
    t, y = data[T].to_numpy(), data[Y].to_numpy()
    point = ipw_ate(t, y, propensity(data, z_cols))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(data), len(data))
        b = data.iloc[idx]
        boots.append(ipw_ate(b[T].to_numpy(), b[Y].to_numpy(), propensity(b, z_cols)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min(np.mean(np.array(boots) <= 0), np.mean(np.array(boots) >= 0))
    return pd.Series({"ate": point, "ic_inf": lo, "ic_sup": hi, "p": min(p, 1.0)})


def balance(data: pd.DataFrame, z_cols: list[str], ps: np.ndarray) -> pd.DataFrame:
    """Diferencia de medias estandarizada (SMD) de cada confusor, antes y después de ponderar."""
    t = data[T].to_numpy()
    w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
    rows = {}
    for c in z_cols:
        x = data[c].to_numpy(dtype=float)
        sd = np.sqrt((x[t == 1].var() + x[t == 0].var()) / 2) or 1.0
        raw = (x[t == 1].mean() - x[t == 0].mean()) / sd
        wm1 = np.average(x[t == 1], weights=w[t == 1])
        wm0 = np.average(x[t == 0], weights=w[t == 0])
        rows[c] = {"SMD_antes": raw, "SMD_despues": (wm1 - wm0) / sd}
    return pd.DataFrame(rows).T.abs().sort_values("SMD_antes", ascending=False)


def refutations(model, estimand, estimate, n_sim: int = 100) -> pd.DataFrame:
    """Las tres refutaciones de la consigna, con el criterio de aprobación de cada una."""
    specs = [
        ("Causa común aleatoria", "random_common_cause", {}),
        ("Tratamiento placebo", "placebo_treatment_refuter", {"placebo_type": "permute"}),
        ("Submuestra del 80%", "data_subset_refuter", {"subset_fraction": 0.8}),
    ]
    rows = []
    for nombre, method, kw in specs:
        r = model.refute_estimate(estimand, estimate, method_name=method, random_seed=SEED,
                                  num_simulations=n_sim, **kw)
        rows.append({"prueba": nombre, "efecto_original": estimate.value, "efecto_nuevo": r.new_effect,
                     "p": float(r.refutation_result["p_value"])})
    out = pd.DataFrame(rows)
    # Criterios: el placebo debe dar ≈ 0 y no significativo; las otras dos no deben moverse
    out["aprobada"] = out["p"] > 0.05
    return out


def unobserved_confounder(model, estimand, estimate,
                          on_t: tuple[float, ...] = (0.01, 0.05, 0.10),
                          on_y: tuple[float, ...] = (0.05, 0.10, 0.20)) -> pd.DataFrame:
    """Sensibilidad: ATE si existiera un confusor U de distinta fuerza sobre T y sobre Y."""
    r = model.refute_estimate(estimand, estimate, method_name="add_unobserved_common_cause",
                              confounders_effect_on_treatment="binary_flip",
                              confounders_effect_on_outcome="linear",
                              effect_strength_on_treatment=list(on_t),
                              effect_strength_on_outcome=list(on_y), plotmethod=None)
    grid = np.asarray(r.new_effect_array)
    return pd.DataFrame(grid, index=[f"sobre T = {v}" for v in on_t],
                        columns=[f"sobre Y = {v}" for v in on_y])


# ------------------------------------------------------------------ trampas del DAG


def adjustment_traps(data: pd.DataFrame, z_cols: list[str], complete: pd.Series) -> pd.DataFrame:
    """Efecto de T según el conjunto de ajuste, sobre los mismos casos (M y C observados)."""
    d = data[complete.to_numpy()]
    specs = [("Z (backdoor correcto)", z_cols), ("Z + mediador (cintura)", z_cols + [M]),
             ("Z + colisionador (dx prediabetes)", z_cols + [C]),
             ("Z + mediador + colisionador", z_cols + [M, C])]
    rows = [{"ajuste": n, **regression_effect(d, cols).to_dict()} for n, cols in specs]
    return pd.DataFrame(rows)


def mediation_paths(data: pd.DataFrame, z_cols: list[str], complete: pd.Series) -> pd.Series:
    """Descomposición por producto de coeficientes: total = directo + indirecto (vía M)."""
    d = data[complete.to_numpy()]
    a = sm.OLS(d[M], sm.add_constant(d[[T] + z_cols])).fit().params[T]          # T → M
    full = sm.OLS(d[Y], sm.add_constant(d[[T, M] + z_cols])).fit().params        # Y ~ T + M + Z
    total = sm.OLS(d[Y], sm.add_constant(d[[T] + z_cols])).fit().params[T]
    return pd.Series({"T_a_M_cm": a, "M_a_Y_por_cm": full[M], "directo": full[T],
                      "indirecto": a * full[M], "total": total})


# ------------------------------------------------------------------ EconML


def _nuisance(classifier: bool):
    kw = {"n_estimators": 300, "min_samples_leaf": 20, "random_state": SEED, "n_jobs": -1}
    return RandomForestClassifier(**kw) if classifier else RandomForestRegressor(**kw)


def fit_dml(data: pd.DataFrame, z_cols: list[str], forest: bool = False):
    """Double ML con Random Forest como modelos de ruido.

    Y y T se predicen a partir de Z (W) y de los modificadores (X); el efecto se estima sobre
    los residuos ortogonalizados. LinearDML: τ(x) lineal en X. CausalForestDML: τ(x) no lineal.
    """
    from econml.dml import CausalForestDML, LinearDML

    mods = [_safe(c) for c in EFFECT_MODIFIERS]
    x = data[mods].to_numpy()
    w = data[[c for c in z_cols if c not in mods]].to_numpy()
    common = {"model_y": _nuisance(False), "model_t": _nuisance(True), "discrete_treatment": True,
              "cv": 5, "random_state": SEED}
    est = (CausalForestDML(**common, n_estimators=1000, min_samples_leaf=20) if forest
           else LinearDML(**common))
    return est.fit(data[Y].to_numpy(), data[T].to_numpy(), X=x, W=w), mods


DOSE_CAP_HOURS = 15.0  # ≈ percentil 95 de la actividad recreativa semanal


def dose_response(data: pd.DataFrame, minutes: pd.Series, z_cols: list[str],
                  cap_hours: float = DOSE_CAP_HOURS) -> pd.Series:
    """T continuo: horas semanales de actividad recreativa equivalente (vigorosa × 2).

    Se usa la actividad de tiempo libre (la palanca de una política de salud) y no la total,
    dominada por la actividad laboral autorreportada (p90 = 42 h/semana). Se recorta en
    `cap_hours` para que unos pocos valores extremos no definan la pendiente.
    """
    from econml.dml import LinearDML

    ok = minutes.notna().to_numpy()
    hours = np.clip(minutes.to_numpy()[ok] / 60, 0, cap_hours)
    est = LinearDML(model_y=_nuisance(False), model_t=_nuisance(False), cv=5, random_state=SEED)
    est.fit(data[Y].to_numpy()[ok], hours, X=None, W=data.loc[ok, z_cols].to_numpy())
    lo, hi = est.ate_interval()
    return pd.Series({"efecto_por_hora": est.ate(), "ic_inf": lo, "ic_sup": hi,
                      "efecto_5h": 5 * est.ate(), "ic_5h_inf": 5 * lo, "ic_5h_sup": 5 * hi,
                      "n": int(ok.sum())})


def sensitivity_table(raw_cohort_fn, analysis_fn) -> pd.DataFrame:
    """ATE (regresión backdoor, HC3) bajo decisiones alternativas de la Fase 1 y de diseño.

    raw_cohort_fn(hba1c_min) -> cohorte; analysis_fn(cohorte) -> muestra analítica.
    """
    def ate(d: pd.DataFrame, tcol: str = T, weights=None, drop_pir_flag: bool = False) -> dict:
        x, _, _ = design_matrix(d, with_t=False)
        if drop_pir_flag:
            x = x.drop(columns="pir_faltante")
        x.insert(0, "_T", d[tcol].to_numpy())
        mod = (sm.WLS(d[Y].to_numpy(), sm.add_constant(x), weights=weights) if weights is not None
               else sm.OLS(d[Y].to_numpy(), sm.add_constant(x)))
        r = mod.fit(cov_type="HC3")
        lo, hi = r.conf_int().loc["_T"]
        return {"ate": r.params["_T"], "ic_inf": lo, "ic_sup": hi, "p": r.pvalues["_T"], "n": len(d)}

    base = analysis_fn(raw_cohort_fn(4.0))
    rec = base.dropna(subset=["mvpa_rec_min"]).assign(_rec=lambda x: (x["mvpa_rec_min"] >= 150).astype(int))
    rows = [
        ("Principal (regresión backdoor)", ate(base)),
        ("Conserva HbA1c < 4%", ate(analysis_fn(raw_cohort_fn(None)))),
        ("Ingreso: solo casos completos", ate(base[base["pir"].notna()], drop_pir_flag=True)),
        ("Pesos muestrales NHANES (WLS)", ate(base, weights=base["peso_mec"].to_numpy())),
        ("T = solo actividad recreativa ≥ 150", ate(rec, tcol="_rec")),
    ]
    return pd.DataFrame([{"especificacion": n, **r} for n, r in rows])
