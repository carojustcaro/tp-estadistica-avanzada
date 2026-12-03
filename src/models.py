"""Fase 3 · Torneo predictivo de clasificación: ¿quién tiene prediabetes o más (HbA1c ≥ 5,7%)?

Cuatro familias bajo el mismo esquema: Train 80% con StratifiedKFold(5) para elegir
hiperparámetros, Test 20% evaluado una sola vez al final.

1. Regresión logística regularizada (L1 / L2 / ElasticNet) → odds ratios
2. Naive Bayes gaussiano → efecto de violar la independencia condicional
3. Árbol CART: sin restricciones (sobreajuste) vs. podado por costo-complejidad (ccp_alpha por CV)
4. Random Forest con búsqueda de hiperparámetros y error OOB

Todo el preprocesamiento vive dentro del Pipeline, así que en cada fold se ajusta solo con
los datos de entrenamiento de ese fold (sin fuga entre folds).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import REFERENCIAS, SEED, Y_BIN

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = "roc_auc"

# Features: confusores + tratamiento + marcadores. Se EXCLUYEN:
# - hba1c (define el target) y glucosa: fuga directa
# - dx_prediabetes y test_glucosa_3a: consecuencia del resultado (fuga / colisionadores)
# - imc y peso: redundantes con cintura (VIF > 9, Fase 2.4)
NUM_FEATURES = ["edad", "pir", "log_mvpa", "sedentario_min_dia", "horas_sueno", "cintura",
                "pas", "pad", "col_total", "hdl", "log_pcr"]
BIN_FEATURES = ["activo", "sexo_mujer", "nacido_eeuu", "seguro_salud", "ecv_previa", "artritis", "cancer",
                "dx_hipertension", "pir_faltante"]
CAT_FEATURES = ["etnia", "educacion", "estado_civil", "tabaquismo", "alcohol"]
FEATURES = NUM_FEATURES + BIN_FEATURES + CAT_FEATURES


def preprocessor(scale: bool = True) -> ColumnTransformer:
    """Mediana + (escalado) para numéricas, moda para binarias, one-hot para categóricas."""
    num = [("imputar", SimpleImputer(strategy="median"))]
    if scale:
        num.append(("escalar", StandardScaler()))
    cats = [[REFERENCIAS[c]] for c in CAT_FEATURES]
    return ColumnTransformer([
        ("num", Pipeline(num), NUM_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN_FEATURES),
        ("cat", OneHotEncoder(drop=cats, sparse_output=False, handle_unknown="ignore"), CAT_FEATURES),
    ], verbose_feature_names_out=False)


def _pipe(model, scale: bool = True) -> Pipeline:
    return Pipeline([("prep", preprocessor(scale)), ("modelo", model)])


# ------------------------------------------------------------------ las cuatro familias


def search_logistic(x: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Familia 1: logística con penalización L1, L2 o ElasticNet; C y l1_ratio por CV."""
    pipe = _pipe(LogisticRegression(solver="saga", max_iter=5000, random_state=SEED))
    grid = {"modelo__C": np.logspace(-3, 1, 9), "modelo__l1_ratio": [0.0, 0.5, 1.0]}
    return GridSearchCV(pipe, grid, cv=CV, scoring=SCORING, n_jobs=-1).fit(x, y)


def search_naive_bayes(x: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Familia 2: GaussianNB (las features son mayoritariamente continuas)."""
    pipe = _pipe(GaussianNB())
    grid = {"modelo__var_smoothing": np.logspace(-9, -1, 9)}
    return GridSearchCV(pipe, grid, cv=CV, scoring=SCORING, n_jobs=-1).fit(x, y)


def fit_unpruned_tree(x: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Familia 3a: árbol sin restricciones, para mostrar el sobreajuste."""
    return _pipe(DecisionTreeClassifier(random_state=SEED), scale=False).fit(x, y)


def ccp_path(x: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Camino de α de la poda por costo-complejidad R_α(T) = R(T) + α|T| (calculado en Train)."""
    prep = preprocessor(scale=False).fit(x)
    path = DecisionTreeClassifier(random_state=SEED).cost_complexity_pruning_path(prep.transform(x), y)
    return path.ccp_alphas[:-1]  # el último α deja solo la raíz


def search_pruned_tree(x: pd.DataFrame, y: pd.Series, n_alphas: int = 40) -> GridSearchCV:
    """Familia 3b: α óptimo por K-Fold CV sobre una grilla del camino de poda."""
    alphas = ccp_path(x, y)
    grid_alphas = np.unique(np.quantile(alphas, np.linspace(0, 1, n_alphas)))
    pipe = _pipe(DecisionTreeClassifier(random_state=SEED), scale=False)
    return GridSearchCV(pipe, {"modelo__ccp_alpha": grid_alphas}, cv=CV, scoring=SCORING,
                        n_jobs=-1).fit(x, y)


def search_random_forest(x: pd.DataFrame, y: pd.Series, n_iter: int = 40) -> RandomizedSearchCV:
    """Familia 4: Random Forest con búsqueda aleatoria y OOB habilitado."""
    pipe = _pipe(RandomForestClassifier(oob_score=True, random_state=SEED, n_jobs=-1), scale=False)
    dist = {
        "modelo__n_estimators": [200, 300, 500],
        "modelo__max_depth": [4, 6, 8, 12, None],
        "modelo__min_samples_split": [2, 10, 20, 50],
        "modelo__min_samples_leaf": [1, 5, 10, 20, 40],
        "modelo__max_features": ["sqrt", "log2", 0.3, 0.5],
    }
    return RandomizedSearchCV(pipe, dist, n_iter=n_iter, cv=CV, scoring=SCORING, random_state=SEED,
                              n_jobs=-1).fit(x, y)


# ------------------------------------------------------------------ evaluación


def evaluate_metrics(model, x: pd.DataFrame, y: pd.Series, threshold: float = 0.5) -> pd.Series:
    """Métricas de clasificación en un conjunto (Test)."""
    p = model.predict_proba(x)[:, 1]
    pred = (p >= threshold).astype(int)
    return pd.Series({
        "ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "Precision": precision_score(y, pred, zero_division=0), "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred), "F1_macro": f1_score(y, pred, average="macro"),
        "F1_ponderado": f1_score(y, pred, average="weighted"),
    })


def expected_calibration_error(y: pd.Series, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE: promedio ponderado de |frecuencia observada − probabilidad media| por bin."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    y = np.asarray(y)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability(model, x: pd.DataFrame, y: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    p = model.predict_proba(x)[:, 1]
    frac, mean = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"prob_media": mean, "frecuencia_obs": frac})


def mdi_vs_permutation(rf_pipe: Pipeline, x_test: pd.DataFrame, y_test: pd.Series,
                       n_repeats: int = 20) -> pd.DataFrame:
    """Importancia por impureza (MDI, aprendida en Train) vs. por permutación (medida en Test).

    La permutación se hace sobre las columnas ORIGINALES (antes del one-hot), así una
    categórica cuenta como una sola variable.
    """
    rf = rf_pipe.named_steps["modelo"]
    names = rf_pipe.named_steps["prep"].get_feature_names_out()
    mdi = pd.Series(rf.feature_importances_, index=names)
    # Agregar las dummies a su variable original para comparar en la misma unidad
    orig = {n: next((c for c in CAT_FEATURES if n.startswith(c + "_")), n) for n in names}
    mdi = mdi.groupby(orig).sum()
    perm = permutation_importance(rf_pipe, x_test, y_test, n_repeats=n_repeats, random_state=SEED,
                                  scoring=SCORING, n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=x_test.columns)
    out = pd.DataFrame({"MDI": mdi, "permutacion": perm_s,
                        "perm_de": pd.Series(perm.importances_std, index=x_test.columns)})
    out["rank_MDI"] = out["MDI"].rank(ascending=False).astype(int)
    out["rank_perm"] = out["permutacion"].rank(ascending=False).astype(int)
    out["cardinalidad"] = [x_test[c].nunique() for c in out.index]
    return out.sort_values("permutacion", ascending=False)


def logistic_odds_ratios(x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Odds ratios con IC 95% de una logística sin penalizar (statsmodels) sobre el mismo diseño.

    La penalización sesga los coeficientes hacia 0 y no da errores estándar válidos, así que
    los OR interpretables se toman del modelo no penalizado. Numéricas estandarizadas: el OR
    es por 1 DE de la variable.
    """
    import statsmodels.api as sm

    prep = preprocessor(scale=True).set_output(transform="pandas").fit(x)
    xt = sm.add_constant(prep.transform(x))
    fit = sm.Logit(np.asarray(y), xt).fit(disp=False)
    ci = fit.conf_int()
    return pd.DataFrame({"OR": np.exp(fit.params), "IC95_inf": np.exp(ci[0]), "IC95_sup": np.exp(ci[1]),
                         "p": fit.pvalues}).drop(index="const").sort_values("OR")


def oob_auc(rf_pipe: Pipeline, y_train: pd.Series) -> float:
    """AUC fuera de bolsa: cada caso evaluado solo por los árboles que no lo vieron."""
    return roc_auc_score(y_train, rf_pipe.named_steps["modelo"].oob_decision_function_[:, 1])


def oob_curve(rf_pipe: Pipeline, x: pd.DataFrame, y: pd.Series,
              sizes: tuple[int, ...] = (25, 50, 100, 200, 300, 500)) -> pd.DataFrame:
    """Convergencia del AUC OOB al crecer el bosque (mismos hiperparámetros del ganador)."""
    params = rf_pipe.named_steps["modelo"].get_params()
    xt = rf_pipe.named_steps["prep"].transform(x)
    rows = []
    for n in sizes:
        rf = RandomForestClassifier(**{**params, "n_estimators": n}).fit(xt, y)
        rows.append({"n_arboles": n, "AUC_OOB": roc_auc_score(y, rf.oob_decision_function_[:, 1])})
    return pd.DataFrame(rows)


def tree_rules(tree_pipe: Pipeline, max_depth: int = 2) -> str:
    """Primeros niveles del árbol en texto (para interpretar el nodo raíz)."""
    from sklearn.tree import export_text

    names = list(tree_pipe.named_steps["prep"].get_feature_names_out())
    return export_text(tree_pipe.named_steps["modelo"], feature_names=names, max_depth=max_depth,
                       show_weights=True, decimals=2)


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURES], df[Y_BIN]
