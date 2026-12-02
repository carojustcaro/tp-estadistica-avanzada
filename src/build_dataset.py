"""Construcción de la cohorte analítica del TP.

Población: adultos de 50+ años, examinados en el MEC (RIDSTATR == 2), SIN diabetes
diagnosticada ni medicación hipoglucemiante, con HbA1c medida.

Contrato de datos (roles causales, ver BITACORA Entrada 4):
    Y  : hba1c                    (LBXGH, %)
    T  : activo (MVPA >= 150 min/sem; vigorosa cuenta doble) | mvpa_min (continua)
    Z  : edad, sexo, etnia, educación, pir, estado civil, nacido en EEUU, tabaquismo,
         alcohol, seguro, antecedentes ECV / artritis / cáncer
    M  : imc, cintura, peso (mediadores: NO se ajustan en el efecto total)
    C  : test_glucosa_3a, dx_prediabetes (colisionadores / descendientes de Y y T)

Uso:
    python -m src.build_dataset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "processed" / "cohorte_50plus.csv"

AGE_MIN = 50
HBA1C_MIN = 4.0  # % · umbral de plausibilidad fisiológica (ver cohort())


def read_xpt(name: str) -> pd.DataFrame:
    df = pd.read_sas(RAW_DIR / f"{name}.xpt", format="xport", encoding="infer")
    df["SEQN"] = df["SEQN"].astype(int)
    return df.set_index("SEQN")


def _clean(s: pd.Series, invalid: tuple[float, ...]) -> pd.Series:
    """Reemplaza códigos 'Refused' / 'Don't know' por NaN."""
    s = s.copy()
    # read_sas devuelve ~5e-79 para ceros exactos en algunos campos
    s[np.isclose(s, 0, atol=1e-10)] = 0
    return s.mask(s.isin(invalid))


def _yes(s: pd.Series) -> pd.Series:
    """Codificación NHANES 1=Sí, 2=No, 7/9=NaN -> 1/0/NaN."""
    s = _clean(s, (7, 9))
    return s.map({1: 1.0, 2: 0.0})


def physical_activity(paq: pd.DataFrame) -> pd.DataFrame:
    """Minutos semanales de actividad moderada a vigorosa (MVPA).

    Dominios: trabajo (vig/mod), transporte (mod), recreación (vig/mod).
    MVPA equivalente = moderada + 2 * vigorosa (guía OMS / PAG 2018).
    """
    def dominio(flag, days, mins):
        f = _clean(paq[flag], (7, 9))
        d = _clean(paq[days], (77, 99))
        m = _clean(paq[mins], (7777, 9999))
        out = d * m
        out[f == 2] = 0.0  # respondió que no realiza esa actividad
        return out

    work_vig = dominio("PAQ605", "PAQ610", "PAD615")
    work_mod = dominio("PAQ620", "PAQ625", "PAD630")
    transp = dominio("PAQ635", "PAQ640", "PAD645")
    rec_vig = dominio("PAQ650", "PAQ655", "PAD660")
    rec_mod = dominio("PAQ665", "PAQ670", "PAD675")

    out = pd.DataFrame(index=paq.index)
    out["min_vig"] = work_vig + rec_vig
    out["min_mod"] = work_mod + transp + rec_mod
    out["mvpa_min"] = out["min_mod"] + 2 * out["min_vig"]
    out["mvpa_rec_min"] = rec_mod + 2 * rec_vig  # solo tiempo libre (análisis de sensibilidad)
    out["activo"] = (out["mvpa_min"] >= 150).astype(float).where(out["mvpa_min"].notna())
    out["sedentario_min_dia"] = _clean(paq["PAD680"], (7777, 9999))
    return out


def build() -> pd.DataFrame:
    demo = read_xpt("P_DEMO")
    df = pd.DataFrame(index=demo.index)
    df["edad"] = demo["RIDAGEYR"]
    df["sexo_mujer"] = (demo["RIAGENDR"] == 2).astype(float)
    df["etnia"] = demo["RIDRETH3"].map({
        1: "Mexicano-americano", 2: "Otro hispano", 3: "Blanco no hispano",
        4: "Negro no hispano", 6: "Asiático no hispano", 7: "Otra/multirracial",
    })
    df["educacion"] = _clean(demo["DMDEDUC2"], (7, 9)).map({
        1: "1_<9no grado", 2: "2_9-11 grado", 3: "3_Secundario", 4: "4_Terciario/incompleto",
        5: "5_Universitario+",
    })
    df["pir"] = demo["INDFMPIR"]  # índice ingreso/pobreza, tope 5
    df["estado_civil"] = _clean(demo["DMDMARTZ"], (77, 99)).map({
        1: "Casado/convive", 2: "Viudo/divorciado/separado", 3: "Nunca casado",
    })
    df["nacido_eeuu"] = _clean(demo["DMDBORN4"], (77, 99)).map({1: 1.0, 2: 0.0})
    df["examinado"] = demo["RIDSTATR"] == 2
    df[["peso_mec", "psu", "estrato"]] = demo[["WTMECPRP", "SDMVPSU", "SDMVSTRA"]]

    # --- Y: HbA1c
    df = df.join(read_xpt("P_GHB")["LBXGH"].rename("hba1c"))

    # --- T: actividad física
    df = df.join(physical_activity(read_xpt("P_PAQ")))

    # --- Mediadores y otros marcadores
    bmx = read_xpt("P_BMX")
    df["imc"], df["cintura"], df["peso"] = bmx["BMXBMI"], bmx["BMXWAIST"], bmx["BMXWT"]
    bp = read_xpt("P_BPXO")
    df["pas"] = bp[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1)
    df["pad"] = bp[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)
    df["col_total"] = read_xpt("P_TCHOL")["LBXTC"]
    df["hdl"] = read_xpt("P_HDL")["LBDHDD"]
    df["pcr"] = read_xpt("P_HSCRP")["LBXHSCRP"]

    # --- Confusores de estilo de vida y salud previa
    smq = read_xpt("P_SMQ")
    ever = _clean(smq["SMQ020"], (7, 9))
    now = _clean(smq["SMQ040"], (7, 9))
    tab = pd.Series(np.nan, index=smq.index, dtype=object)
    tab[ever == 2] = "Nunca"
    tab[(ever == 1) & (now == 3)] = "Ex"
    tab[(ever == 1) & now.isin([1, 2])] = "Actual"
    df["tabaquismo"] = tab

    alq = read_xpt("P_ALQ")
    # ALQ121: 0 nunca en 12 meses, 1 todos los días, 2 casi todos, 3 3-4/sem, 4 2/sem,
    # 5 1/sem, 6 2-3/mes, 7 1/mes, 8 7-11/año, 9 3-6/año, 10 1-2/año (77/99 = NaN)
    freq = _clean(alq["ALQ121"], (77, 99))
    ever_alc = _clean(alq["ALQ111"], (7, 9))
    alcohol = pd.Series(np.nan, index=alq.index, dtype=object)
    alcohol[(ever_alc == 2) | (freq == 0)] = "No bebe"
    alcohol[freq.between(7, 10)] = "Ocasional"      # <= 1 vez/mes
    alcohol[freq.between(4, 6)] = "Moderado"        # 2/mes a 2/semana
    alcohol[freq.between(1, 3)] = "Frecuente"       # >= 3 veces/semana
    df["alcohol"] = alcohol

    df["seguro_salud"] = _yes(read_xpt("P_HIQ")["HIQ011"])
    df["horas_sueno"] = read_xpt("P_SLQ")["SLD012"]

    mcq = read_xpt("P_MCQ")
    ecv_cols = ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]
    ecv = pd.concat([_yes(mcq[c]) for c in ecv_cols], axis=1)
    df["ecv_previa"] = ecv.max(axis=1).where(ecv.notna().any(axis=1))
    df["artritis"] = _yes(mcq["MCQ160A"])
    df["cancer"] = _yes(mcq["MCQ220"])

    bpq = read_xpt("P_BPQ")
    df["dx_hipertension"] = _yes(bpq["BPQ020"])

    # --- Diabetes: criterio de exclusión + colisionadores
    diq = read_xpt("P_DIQ")
    df["dx_diabetes"] = _clean(diq["DIQ010"], (7, 9))  # 1 sí, 2 no, 3 borderline
    df["insulina"] = _yes(diq["DIQ050"])
    df["hipoglucemiantes"] = _yes(diq["DIQ070"])
    df["dx_prediabetes"] = _yes(diq["DIQ160"])          # C: colisionador
    df["test_glucosa_3a"] = _yes(diq["DIQ180"])         # C: colisionador
    return df


def cohort(df: pd.DataFrame, verbose: bool = True,
           hba1c_min: float | None = HBA1C_MIN) -> pd.DataFrame:
    """Aplica los criterios de inclusión en orden y reporta el N de cada paso.

    hba1c_min: umbral de plausibilidad. HbA1c < 4% implica una glucosa media estimada
    < 68 mg/dL sostenida 3 meses, incompatible con una persona ambulatoria sin tratamiento:
    se trata como error de medición (hemoglobinopatía, vida eritrocitaria acortada, error
    de laboratorio). `hba1c_min=None` conserva esos casos para el análisis de sensibilidad.
    """
    steps = [
        ("Total P_DEMO", pd.Series(True, index=df.index)),
        (f"Edad >= {AGE_MIN}", df["edad"] >= AGE_MIN),
        ("Examinado en MEC", df["examinado"]),
        ("Sin diabetes diagnosticada", df["dx_diabetes"] != 1),
        ("Sin insulina ni hipoglucemiantes", (df["insulina"] != 1) & (df["hipoglucemiantes"] != 1)),
        ("HbA1c disponible", df["hba1c"].notna()),
    ]
    if hba1c_min is not None:
        steps.append((f"HbA1c plausible (>= {hba1c_min:g}%)", df["hba1c"] >= hba1c_min))
    mask = pd.Series(True, index=df.index)
    for label, cond in steps:
        mask &= cond
        if verbose:
            print(f"  {label:35s} N = {mask.sum():6,d}")
    out = df[mask].drop(columns=["examinado", "dx_diabetes", "insulina", "hipoglucemiantes"])
    out["prediabetes_plus"] = (out["hba1c"] >= 5.7).astype(int)
    return out


def main() -> None:
    print("Flujo de selección de la cohorte:")
    data = cohort(build())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT_PATH)
    print(f"\nGuardado: {OUT_PATH.relative_to(ROOT)}  ({data.shape[0]} filas x {data.shape[1]} columnas)")


if __name__ == "__main__":
    main()
