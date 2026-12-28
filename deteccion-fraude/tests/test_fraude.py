import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fraude as fr  # noqa: E402


def test_evaluar_alertas_cuentas():
    alerta = np.array([1, 1, 0, 0, 1], bool)
    fraude = np.array([1, 0, 1, 0, 0], bool)
    monto = np.array([100.0, 50.0, 30.0, 10.0, 5.0])
    r = fr.evaluar_alertas(alerta, fraude, monto, costo_alerta=2.0)
    assert r["alertas"] == 3 and r["fraudes_detectados"] == 1
    assert r["monto_fraude_total"] == 130 and r["monto_evitado"] == 100
    assert r["costo_revision"] == 6 and r["ahorro_neto"] == 94
    assert r["perdida_final"] == 130 - 100 + 6
    assert np.isclose(r["precision"], 1 / 3) and np.isclose(r["recall"], 0.5)


def test_sin_alertas_no_ahorra():
    fraude = np.array([1, 0, 1], bool)
    r = fr.evaluar_alertas(np.zeros(3, bool), fraude, np.array([5.0, 1.0, 7.0]), 1.0)
    assert r["ahorro_neto"] == 0 and r["perdida_final"] == 12


def test_curva_capacidad_ordena_por_puntaje():
    puntaje = np.array([0.9, 0.1, 0.8, 0.2])
    fraude = np.array([1, 0, 0, 1], bool)
    monto = np.array([10.0, 1.0, 1.0, 30.0])
    c = fr.curva_capacidad(puntaje, fraude, monto, [1, 2, 3, 4])
    assert list(np.round(c["pct_monto_evitado"], 3)) == [0.25, 0.25, 1.0, 1.0]


def test_bootstrap_contiene_el_valor_observado():
    rng = np.random.default_rng(0)
    fraude = rng.random(5000) < 0.01
    monto = rng.exponential(50, 5000)
    alerta = fraude | (rng.random(5000) < 0.02)
    obs = fr.evaluar_alertas(alerta, fraude, monto, 5.0)["ahorro_neto"]
    lo, hi = fr.ahorro_bootstrap(alerta, fraude, monto, 5.0, B=300)
    assert lo < obs < hi
