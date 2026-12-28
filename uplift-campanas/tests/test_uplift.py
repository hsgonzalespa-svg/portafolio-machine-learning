import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import uplift as up  # noqa: E402


def experimento(n=30_000, semilla=0):
    """Experimento simulado: el correo solo funciona en quienes tienen x = 1."""
    rng = np.random.default_rng(semilla)
    x = rng.integers(0, 2, n)
    brazo = rng.choice(up.BRAZOS, n)
    p = 0.10 + np.where((brazo != "control") & (x == 1), 0.10, 0.0)
    y = (rng.random(n) < p).astype(int)
    return x, brazo, y


def test_qini_premia_al_que_ordena_bien():
    x, brazo, y = experimento()
    m = np.isin(brazo, ["control", "mujeres"])
    t = brazo[m] == "mujeres"
    bueno = x[m] + np.random.default_rng(1).random(m.sum()) * 0.01
    azar = np.random.default_rng(2).random(m.sum())
    assert up.coef_qini(bueno, y[m], t) > 0.15
    assert abs(up.coef_qini(azar, y[m], t)) < 0.1


def test_valor_politica_recupera_el_efecto_real():
    x, brazo, y = experimento(90_000)
    todos = up.valor_politica(np.repeat("mujeres", len(y)), brazo, y)
    nadie = up.valor_politica(np.repeat("control", len(y)), brazo, y)
    # efecto real promedio = 0.10 x mitad de la base = 0.05
    assert abs((todos - nadie) - 0.05) < 0.01
    solo_x = up.valor_politica(np.where(x == 1, "mujeres", "control"), brazo, y)
    assert abs(solo_x - todos) < 0.01  # contactar solo a x = 1 logra lo mismo


def test_balance_y_impacto():
    x, brazo, y = experimento()
    d = pd.DataFrame({"brazo": brazo, "visita": y, "compra": y, "gasto": y * 10.0})
    bal = up.balance(pd.DataFrame({"x": x.astype(float)}), d["brazo"])
    assert bal["dif_estandarizada"].abs().max() < 0.05
    ate = up.impacto_promedio(d).set_index(["brazo", "resultado"])
    assert ate.loc[("mujeres", "visita"), "ic_inf"] < 0.05 < ate.loc[("mujeres", "visita"), "ic_sup"]
