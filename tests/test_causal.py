"""Tests de Fase 4 sobre un DAG simulado con efecto causal conocido.

Estructura simulada (igual a la del TP): Z → T, Z → Y, T → Y (efecto directo),
T → M → Y (mediación), T → C ← Y (colisionador).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.causal import (
    C,
    M,
    adjustment_traps,
    balance,
    causal_graph,
    fit_dowhy,
    ipw_ate,
    mediation_paths,
    naive_effect,
    propensity,
    regression_effect,
)
from src.preprocessing import T, Y

DIRECTO, T_A_M, M_A_Y = -0.10, -2.0, 0.02  # total = −0,10 + (−2,0 × 0,02) = −0,14
TOTAL = DIRECTO + T_A_M * M_A_Y


@pytest.fixture(scope="module")
def sim():
    rng = np.random.default_rng(42)
    n = 20000
    z1, z2 = rng.normal(size=n), rng.integers(0, 2, n).astype(float)
    t = (rng.random(n) < 1 / (1 + np.exp(-(0.8 * z1 - 0.5 * z2)))).astype(int)
    m = 95 + T_A_M * t + 3 * z1 + rng.normal(scale=5, size=n)
    y = 5.7 + DIRECTO * t + M_A_Y * (m - 95) + 0.3 * z1 + 0.2 * z2 + rng.normal(scale=0.4, size=n)
    c = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 1.5 * t + 3 * (y - 5.7))))).astype(int)
    data = pd.DataFrame({"z1": z1, "z2": z2, T: t, Y: y, M: m, C: c})
    return data, ["z1", "z2"]


def test_grafo_contiene_los_roles(sim):
    _, z = sim
    g = causal_graph(z)
    for arista in [f"{T} -> {Y}", f"{T} -> {M}", f"{M} -> {Y}", f"{T} -> {C}", f"{Y} -> {C}", f"z1 -> {T}"]:
        assert arista in g
    assert "U ->" not in g and "U ->" in causal_graph(z, include_u=True)


def test_backdoor_elige_z_sin_mediador_ni_colisionador(sim):
    data, z = sim
    _, estimand = fit_dowhy(data, z)
    assert set(estimand.get_backdoor_variables()) == set(z)


def test_con_confusor_no_observado_no_es_identificable(sim):
    data, z = sim
    _, estimand = fit_dowhy(data, z, include_u=True)
    assert not estimand.get_backdoor_variables()


def test_ajuste_backdoor_recupera_el_efecto_total_y_el_ingenuo_esta_sesgado(sim):
    data, z = sim
    adj = regression_effect(data, z)
    assert adj["ic_inf"] < TOTAL < adj["ic_sup"]
    assert abs(naive_effect(data)["ate"] - TOTAL) > 0.05


def test_trampas_mediador_y_colisionador(sim):
    data, z = sim
    traps = adjustment_traps(data, z, pd.Series(True, index=data.index)).set_index("ajuste")["ate"]
    assert traps["Z (backdoor correcto)"] == pytest.approx(TOTAL, abs=0.02)
    assert traps["Z + mediador (cintura)"] == pytest.approx(DIRECTO, abs=0.02)  # solo el efecto directo
    assert abs(traps["Z + colisionador (dx prediabetes)"] - TOTAL) > 0.03     # sesgo de Berkson


def test_descomposicion_de_mediacion_es_aditiva(sim):
    data, z = sim
    m = mediation_paths(data, z, pd.Series(True, index=data.index))
    assert m["directo"] + m["indirecto"] == pytest.approx(m["total"], abs=1e-10)
    assert m["T_a_M_cm"] == pytest.approx(T_A_M, abs=0.2)


def test_ipw_recupera_el_efecto_y_balancea(sim):
    data, z = sim
    ps = propensity(data, z)
    assert ipw_ate(data[T].to_numpy(), data[Y].to_numpy(), ps) == pytest.approx(TOTAL, abs=0.03)
    b = balance(data, z, ps)
    assert (b["SMD_despues"] < 0.05).all() and (b["SMD_antes"] > 0.1).any()
