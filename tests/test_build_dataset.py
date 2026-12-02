"""Tests de la construcción de la cohorte.

Dos niveles:
- Unitarios (datos sintéticos): verifican la lógica de recodificación sin depender del CDC.
- De integración (marca `datos`): verifican el contrato de la cohorte real. Se saltean si
  no están los .xpt descargados.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.build_dataset import RAW_DIR, _clean, _yes, build, cohort, physical_activity

# ---------------------------------------------------------------- unitarios


def test_clean_reemplaza_codigos_no_sabe_no_responde():
    s = pd.Series([1, 2, 7, 9, 3])
    out = _clean(s, (7, 9))
    assert out.isna().tolist() == [False, False, True, True, False]


def test_yes_mapea_1_2_y_descarta_7_9():
    out = _yes(pd.Series([1, 2, 7, 9]))
    assert out.iloc[:2].tolist() == [1.0, 0.0]
    assert out.iloc[2:].isna().all()


def _paq(**over):
    """Fila de P_PAQ donde la persona no hace ninguna actividad."""
    base = {
        "PAQ605": 2, "PAQ610": np.nan, "PAD615": np.nan,
        "PAQ620": 2, "PAQ625": np.nan, "PAD630": np.nan,
        "PAQ635": 2, "PAQ640": np.nan, "PAD645": np.nan,
        "PAQ650": 2, "PAQ655": np.nan, "PAD660": np.nan,
        "PAQ665": 2, "PAQ670": np.nan, "PAD675": np.nan,
        "PAD680": 300,
    }
    base.update(over)
    return pd.DataFrame([base])


def test_mvpa_cero_si_no_hace_actividad():
    out = physical_activity(_paq())
    assert out["mvpa_min"].iloc[0] == 0
    assert out["activo"].iloc[0] == 0


def test_mvpa_vigorosa_cuenta_doble():
    # 3 días x 30 min de vigorosa recreativa = 90 min -> 180 min equivalentes
    out = physical_activity(_paq(PAQ650=1, PAQ655=3, PAD660=30))
    assert out["min_vig"].iloc[0] == 90
    assert out["mvpa_min"].iloc[0] == 180
    assert out["activo"].iloc[0] == 1


def test_mvpa_umbral_150_es_inclusivo():
    # 5 días x 30 min de caminata (transporte) = 150 min exactos
    out = physical_activity(_paq(PAQ635=1, PAQ640=5, PAD645=30))
    assert out["mvpa_min"].iloc[0] == 150
    assert out["activo"].iloc[0] == 1


def test_mvpa_faltante_si_minutos_no_sabe():
    out = physical_activity(_paq(PAQ665=1, PAQ670=3, PAD675=9999))
    assert np.isnan(out["mvpa_min"].iloc[0])
    assert np.isnan(out["activo"].iloc[0])


# ---------------------------------------------------------------- integración

hay_datos = (RAW_DIR / "P_DEMO.xpt").exists()


@pytest.fixture(scope="module")
def cohorte():
    return cohort(build(), verbose=False)


@pytest.mark.datos
@pytest.mark.skipif(not hay_datos, reason="Faltan los .xpt: correr python -m src.data_download")
class TestContratoCohorte:
    def test_tamano_muestral(self, cohorte):
        assert len(cohorte) == 3228
        assert len(cohorte) >= 1500  # requisito del enunciado

    def test_excluye_hba1c_implausible(self, cohorte):
        assert cohorte["hba1c"].min() >= 4.0

    def test_sensibilidad_conserva_los_3_implausibles(self):
        completa = cohort(build(), verbose=False, hba1c_min=None)
        assert len(completa) == 3231
        assert (completa["hba1c"] < 4.0).sum() == 3

    def test_un_registro_por_persona(self, cohorte):
        assert cohorte.index.is_unique

    def test_solo_50_o_mas(self, cohorte):
        assert cohorte["edad"].min() >= 50

    def test_y_siempre_presente(self, cohorte):
        assert cohorte["hba1c"].notna().all()

    def test_excluye_variables_de_diagnostico(self, cohorte):
        # El criterio de exclusión no debe quedar como columna (evita usarlo como feature)
        for col in ["dx_diabetes", "insulina", "hipoglucemiantes"]:
            assert col not in cohorte.columns

    def test_target_binario_coherente_con_y(self, cohorte):
        assert ((cohorte["hba1c"] >= 5.7) == (cohorte["prediabetes_plus"] == 1)).all()

    def test_tratamiento_coherente_con_minutos(self, cohorte):
        ok = cohorte.dropna(subset=["mvpa_min"])
        assert ((ok["mvpa_min"] >= 150) == (ok["activo"] == 1)).all()

    def test_tratamiento_con_soporte_en_ambos_grupos(self, cohorte):
        p = cohorte["activo"].mean()
        assert 0.2 < p < 0.8
