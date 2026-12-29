import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src/validacion"))
import pruebas as pr  # noqa: E402
import replica as rp  # noqa: E402


def test_psi_cero_si_no_cambia():
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert pr.psi(x, x)[0] < 1e-9


def test_psi_detecta_cambio():
    rng = np.random.default_rng(0)
    assert pr.psi(pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(1, 1, 5000)))[0] > 0.25


def test_backtesting_detecta_subestimacion():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"g": "A", "pd": 0.05, "malo": (rng.random(4000) < 0.08).astype(int)})
    assert pr.backtesting(df, "g")["resultado"].iloc[0] == "Subestima"
    df["malo"] = (rng.random(4000) < 0.05).astype(int)
    assert pr.backtesting(df, "g")["resultado"].iloc[0] == "Adecuada"


def test_hosmer_lemeshow_no_rechaza_bien_calibrado():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.4, 20000)
    y = (rng.random(20000) < p).astype(int)
    assert pr.hosmer_lemeshow(y, p)[1] > 0.01


def test_irls_coincide_con_coeficientes_conocidos():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20000, 2))
    b = np.array([-1.0, 0.8, -0.5])
    y = (rng.random(20000) < 1 / (1 + np.exp(-(b[0] + X @ b[1:])))).astype(int)
    assert np.allclose(rp.logistica_irls(X, y), b, atol=0.08)


def test_sql_y_formula_dan_el_mismo_puntaje():
    spec = {"variables_modelo": ["x", "c"], "intercepto": -2.0, "coeficientes": {"x": -0.5, "c": -1.0},
            "escala": {"puntaje_base": 600, "odds_base": 20.0, "pdo": 20.0},
            "variables": {"x": {"tipo": "numerica", "cortes": [1.0, 2.0], "woe": {"T0": 0.3, "T1": 0.0, "T2": -0.4, "Sin dato": -0.1}},
                          "c": {"tipo": "categorica", "grupos": {"a": "a", "b": "b"}, "woe": {"a": 0.2, "b": -0.2, "Otros": 0.0}}}}
    base = pd.DataFrame({"id": range(5), "x": [0.5, 1.0, 1.5, 3.0, np.nan], "c": ["a", "b", "z", "a", "b"]})
    s = rp.puntuar_sql(base, spec)
    woe_x = np.array([0.3, 0.3, 0.0, -0.4, -0.1])
    woe_c = np.array([0.2, -0.2, 0.0, 0.2, -0.2])
    logit = -2.0 - 0.5 * woe_x - 1.0 * woe_c
    assert np.allclose(s["pd"], 1 / (1 + np.exp(-logit)))
    factor = 20 / np.log(2)
    assert np.allclose(s["puntaje"], np.round(600 - factor * np.log(20) - factor * logit, 2))
