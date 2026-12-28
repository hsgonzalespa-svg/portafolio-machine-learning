import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import scorecard as sc  # noqa: E402


@pytest.fixture(scope="module")
def datos():
    rng = np.random.default_rng(0)
    n = 20_000
    uso = rng.uniform(0, 1.2, n)
    edad = rng.integers(21, 90, n)
    atrasos = rng.poisson(0.3, n).astype(float)
    atrasos[rng.choice(n, 40, replace=False)] = 98
    ingreso = rng.lognormal(8.5, 0.5, n)
    ingreso[rng.random(n) < 0.2] = np.nan
    logit = -3 + 2.2 * uso - 0.03 * (edad - 50) + 0.8 * np.minimum(atrasos, 5)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"uso_lineas_revolventes": uso, "edad": edad, "atrasos_30_59": atrasos,
                         "ingreso_mensual": ingreso, sc.OBJETIVO: y})


def test_binning_es_monotono_y_respeta_minimos(datos):
    for v in ["uso_lineas_revolventes", "edad"]:
        b = sc.binning_monotono(datos[v], datos[sc.OBJETIVO], v)
        t = b.tabla[~b.tabla["tramo"].isin([sc.SIN_DATO, sc.CODIGO])]
        d = np.diff(t["tasa_malos"].to_numpy())
        assert (d > 0).all() or (d < 0).all()
        assert (t["pct_clientes"] >= 0.03 - 1e-9).all()
        assert len(t) <= 6


def test_codigos_y_nulos_van_en_tramos_aparte(datos):
    b = sc.binning_monotono(datos["atrasos_30_59"], datos[sc.OBJETIVO], "atrasos_30_59")
    assert sc.CODIGO in set(b.tabla["tramo"])
    bi = sc.binning_monotono(datos["ingreso_mensual"], datos[sc.OBJETIVO], "ingreso_mensual")
    assert sc.SIN_DATO in set(bi.tabla["tramo"])


def test_puntaje_ordena_igual_que_la_probabilidad(datos):
    vars_ = ["uso_lineas_revolventes", "edad", "atrasos_30_59"]
    bins = sc.ajustar_binnings(datos, vars_)
    woe = sc.transformar_woe(datos, bins, vars_)
    lr, usadas, _ = sc.ajustar_logistica(woe, datos[sc.OBJETIVO], vars_)
    tabla = sc.tabla_puntaje(lr, usadas, bins)
    puntaje = sc.puntuar(datos, tabla, bins)
    p = lr.predict_proba(woe[usadas])[:, 1]
    # el puntaje redondeado y la probabilidad deben ordenar casi igual
    assert np.corrcoef(puntaje.rank(), (-p).argsort().argsort())[0, 1] > 0.98
    # y la escala debe devolver la misma probabilidad que la logística
    pd_escala = sc.Escala().pd_desde_puntaje(puntaje)
    assert np.abs(pd_escala - p).mean() < 0.01


def test_psi_es_cero_con_la_misma_poblacion_y_crece_con_un_cambio():
    rng = np.random.default_rng(1)
    base = pd.Series(rng.normal(600, 30, 50_000))
    assert sc.psi(base, base.sample(frac=1, random_state=2))[0] < 0.001
    assert sc.psi(base, base + 20)[0] > 0.25


def test_sql_da_el_mismo_puntaje(datos):
    vars_ = ["uso_lineas_revolventes", "edad", "atrasos_30_59"]
    bins = sc.ajustar_binnings(datos, vars_)
    woe = sc.transformar_woe(datos, bins, vars_)
    lr, usadas, _ = sc.ajustar_logistica(woe, datos[sc.OBJETIVO], vars_)
    tabla = sc.tabla_puntaje(lr, usadas, bins)
    con = sqlite3.connect(":memory:")
    datos.rename_axis("id").reset_index().to_sql("solicitudes", con, index=False)
    s_sql = pd.read_sql(sc.a_sql(tabla, bins), con).set_index("id")["puntaje"]
    assert (s_sql.sort_index() == sc.puntuar(datos, tabla, bins).sort_index()).all()
