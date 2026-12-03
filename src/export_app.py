"""Exporta los artefactos que consume la web app (artifacts/).

La app no reentrena nada: muestra resultados auditados. Este script los regenera de forma
determinística a partir de los .xpt del CDC, con las mismas decisiones del notebook.

Genera:
- cohorte_app.csv        muestra analítica con las variables de la app, PC1-PC2 y partición
- modelo_predictivo.joblib  logística Lasso (C = 0,1) ajustada en Train (ganadora de la Fase 3)
- modelo_bootstrap.joblib   200 réplicas bootstrap de la logística (intervalo de la probabilidad)
- pca.joblib             pipeline mediana + escalado + PCA ajustado en Train
- cate_grid.csv          CATE de LinearDML con IC 95% en una grilla edad × sexo × ingreso
- app_meta.json          tasa base, métricas y rangos de las variables para los controles

Los resultados causales globales (ATE, refutaciones, trampas, DAG) salen del notebook en
artifacts/causal_results.json.

Uso:
    python -m src.export_app
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.build_dataset import ROOT, build, cohort
from src.causal import causal_data, fit_dml
from src.models import CAT_FEATURES, FEATURES, NUM_FEATURES, _pipe, expected_calibration_error, xy
from src.preprocessing import PCA_VARS, SEED, Y_BIN, Y, analysis_sample, pca_pipeline, split

ART = ROOT / "artifacts"
N_BOOT = 200
BEST_C = 0.1  # hiperparámetros elegidos por la búsqueda de la Fase 3 (Lasso)


def lasso() -> object:
    return _pipe(LogisticRegression(C=BEST_C, l1_ratio=1.0, solver="saga", max_iter=5000,
                                    random_state=SEED))


def main() -> None:
    ART.mkdir(exist_ok=True)
    datos = analysis_sample(cohort(build(), verbose=False))
    train, test = split(datos)

    # --- PCA (Train) y proyección de toda la muestra
    pca = pca_pipeline(n_components=2).fit(train[PCA_VARS])
    joblib.dump(pca, ART / "pca.joblib")
    comps = pca.transform(datos[PCA_VARS])

    # --- Modelo predictivo y bootstrap
    x_tr, y_tr = xy(train)
    x_te, y_te = xy(test)
    modelo = lasso().fit(x_tr, y_tr)
    joblib.dump(modelo, ART / "modelo_predictivo.joblib")
    p_te = modelo.predict_proba(x_te)[:, 1]

    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(x_tr), len(x_tr))
        boots.append(clone(lasso()).fit(x_tr.iloc[idx], y_tr.iloc[idx]))
    joblib.dump(boots, ART / "modelo_bootstrap.joblib", compress=3)

    # --- Tabla de la app
    cols = sorted(set(FEATURES + PCA_VARS + [Y, Y_BIN, "mvpa_min", "mvpa_rec_min", "imc", "peso"]))
    app = datos[cols].copy()
    app["PC1"], app["PC2"] = comps[:, 0], comps[:, 1]
    app["particion"] = np.where(app.index.isin(test.index), "Test", "Train")
    app["prob_modelo"] = modelo.predict_proba(app[FEATURES])[:, 1]
    app.round(4).to_csv(ART / "cohorte_app.csv")

    # --- CATE en grilla (LinearDML, mismos modificadores que el notebook)
    data_c, z_cols = causal_data(datos)
    ldml, mods = fit_dml(data_c, z_cols, forest=False)
    edades = np.arange(50, 81)
    pirs = np.round(np.arange(0, 5.01, 0.5), 1)
    grid = np.array([(e, s, p) for e in edades for s in (0, 1) for p in pirs], dtype=float)
    lo, hi = ldml.effect_interval(grid)
    cate = pd.DataFrame(grid, columns=["edad", "sexo_mujer", "pir"])
    cate["cate"], cate["ic_inf"], cate["ic_sup"] = ldml.effect(grid), lo, hi
    cate.round(5).to_csv(ART / "cate_grid.csv", index=False)

    # --- Metadatos para los controles de la app
    num_ranges = {c: {"min": float(datos[c].quantile(0.01)), "max": float(datos[c].quantile(0.99)),
                      "mediana": float(datos[c].median())}
                  for c in NUM_FEATURES + ["mvpa_min", "imc", "peso"]}
    meta = {
        "n": int(len(datos)), "n_train": int(len(train)), "n_test": int(len(test)),
        "tasa_base": float(datos[Y_BIN].mean()),
        "auc_test": float(roc_auc_score(y_te, p_te)), "ece_test": expected_calibration_error(y_te, p_te),
        "rangos": num_ranges,
        "categorias": {c: sorted(datos[c].dropna().unique().tolist()) for c in CAT_FEATURES},
        "pca_varianza": pca.named_steps["pca"].explained_variance_ratio_.tolist(),
        "pca_cargas": dict(zip(PCA_VARS, pca.named_steps["pca"].components_.T.tolist(), strict=False)),
        "n_bootstrap": N_BOOT,
    }
    (ART / "app_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Artefactos exportados a {ART.relative_to(ROOT)} · AUC Test = {meta['auc_test']:.3f}")


if __name__ == "__main__":
    main()
