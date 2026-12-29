"""VALIDACIÓN INDEPENDIENTE: réplica del modelo desde los datos fuente.

La réplica no reutiliza el código del equipo desarrollador. Reconstruye la base y las
variables en SQL (DuckDB) a partir del archivo original, aplica la especificación
entregada y vuelve a estimar el modelo para compararlo con lo reportado.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]

SQL_BASE = """
WITH fuente AS (
    SELECT row_number() OVER () - 1 AS id, *
    FROM read_csv('{ruta}', header = true, all_varchar = true)
)
SELECT
    id,
    strptime(issue_d, '%b-%Y')::DATE                                         AS fecha,
    CASE WHEN loan_status = 'Charged Off' THEN 1 ELSE 0 END                  AS malo,
    TRY_CAST(annual_inc AS DOUBLE)                                           AS ingreso_anual,
    TRY_CAST(dti AS DOUBLE)                                                  AS dti,
    TRY_CAST(revol_util AS DOUBLE)                                           AS uso_revolvente,
    TRY_CAST(installment AS DOUBLE) * 12 / NULLIF(TRY_CAST(annual_inc AS DOUBLE), 0) AS cuota_ingreso,
    date_diff('day', strptime(earliest_cr_line, '%b-%Y'), strptime(issue_d, '%b-%Y')) / 365.25
                                                                             AS antiguedad_crediticia_anios,
    TRY_CAST(open_acc AS DOUBLE)                                             AS cuentas_abiertas,
    TRY_CAST(total_acc AS DOUBLE)                                            AS cuentas_totales,
    TRY_CAST(mort_acc AS DOUBLE)                                             AS hipotecas,
    TRY_CAST(loan_amnt AS DOUBLE)                                            AS monto,
    grade                                                                    AS grado,
    COALESCE(emp_length, 'Sin dato')                                         AS antiguedad_laboral,
    CASE WHEN home_ownership IN ('NONE', 'ANY') THEN 'OTHER' ELSE home_ownership END AS vivienda,
    purpose                                                                  AS proposito,
    verification_status                                                      AS verificacion_ingreso
FROM fuente
WHERE trim(term) = '36 months' AND application_type = 'INDIVIDUAL'
"""


def base_desde_fuente(ruta_csv=None) -> pd.DataFrame:
    ruta = ruta_csv or RAIZ / "data/raw/lending_club_loan_two.csv"
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = true")
    df = con.execute(SQL_BASE.format(ruta=str(ruta))).df()
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df


def cargar_entrega():
    E = RAIZ / "entrega_desarrollo"
    spec = json.load(open(E / "especificacion_modelo.json"))
    reporte = json.load(open(E / "metricas_reportadas.json"))
    puntuados = pd.read_csv(E / "muestra_puntuada.csv.gz")
    return spec, reporte, puntuados


def _n(x) -> str:
    return f"CAST({float(x)!r} AS DOUBLE)"


def sql_puntaje(spec: dict, tabla: str = "base") -> str:
    """Traduce la especificación a SQL: es la prueba del motor de cálculo."""
    partes = []
    for v in spec["variables_modelo"]:
        s = spec["variables"][v]
        if s["tipo"] == "numerica":
            ramas = [f"WHEN {v} IS NULL THEN {_n(s['woe'].get('Sin dato', 0.0))}"]
            for i, c in enumerate(s["cortes"]):
                ramas.append(f"WHEN {v} <= {_n(c)} THEN {_n(s['woe'].get(f'T{i}', 0.0))}")
            ramas.append(f"ELSE {_n(s['woe'].get(f'T{len(s['cortes'])}', 0.0))}")
        else:
            otros = s["woe"].get("Otros", 0.0)
            ramas = [f"WHEN {v} = '{k}' THEN {_n(s['woe'].get(g, otros))}" for k, g in s["grupos"].items()]
            ramas.append(f"ELSE {_n(otros)}")
        partes.append(f"{_n(spec['coeficientes'][v])} * (CASE {' '.join(ramas)} END)")
    logit = f"{_n(spec['intercepto'])} + " + " + ".join(partes)
    e = spec["escala"]
    factor = e["pdo"] / np.log(2)
    offset = e["puntaje_base"] - factor * np.log(e["odds_base"])
    return (f"SELECT id, 1 / (1 + exp(-({logit}))) AS pd, "
            f"round({_n(offset)} - {_n(factor)} * ({logit}), 2) AS puntaje FROM {tabla}")


def puntuar_sql(base: pd.DataFrame, spec: dict) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("base", base)
    return con.execute(sql_puntaje(spec)).df()


# ---------------------------------------------------------------------------
# Re-estimación independiente (WoE y coeficientes) con los mismos cortes
# ---------------------------------------------------------------------------
def etiquetar(base: pd.DataFrame, v: str, s: dict) -> pd.Series:
    x = base[v]
    if s["tipo"] == "numerica":
        idx = np.searchsorted(np.array(s["cortes"]), x.to_numpy(), side="left")
        return pd.Series(np.where(x.isna(), "Sin dato", [f"T{i}" for i in idx]), index=base.index)
    return x.astype(str).map(lambda k: s["grupos"].get(k, "Otros"))


def woe_independiente(etiqueta: pd.Series, y: pd.Series) -> pd.Series:
    t = pd.crosstab(etiqueta, y)
    buenos, malos = t.get(0, 0) + 0.5, t.get(1, 0) + 0.5
    return np.log((buenos / buenos.sum()) / (malos / malos.sum()))


def logistica_irls(X: np.ndarray, y: np.ndarray, iter_max: int = 50) -> np.ndarray:
    """Máxima verosimilitud por mínimos cuadrados reponderados (implementación propia)."""
    X1 = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X1.shape[1])
    for _ in range(iter_max):
        p = 1 / (1 + np.exp(-X1 @ b))
        w = p * (1 - p)
        z = X1 @ b + (y - p) / np.clip(w, 1e-12, None)
        nuevo = np.linalg.solve(X1.T @ (X1 * w[:, None]), X1.T @ (w * z))
        if np.max(np.abs(nuevo - b)) < 1e-10:
            b = nuevo
            break
        b = nuevo
    return b


def errores_estandar(X: np.ndarray, b: np.ndarray) -> np.ndarray:
    X1 = np.column_stack([np.ones(len(X)), X])
    p = 1 / (1 + np.exp(-X1 @ b))
    cov = np.linalg.inv(X1.T @ (X1 * (p * (1 - p))[:, None]))
    return np.sqrt(np.diag(cov))
