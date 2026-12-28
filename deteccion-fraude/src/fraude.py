"""Detección de fraude con tarjeta: modelos para clases muy desbalanceadas y reglas de
alerta según el costo del fraude perdido frente al costo de revisar una alerta."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VARIABLES = [f"V{i}" for i in range(1, 29)] + ["log_monto", "hora"]


def cargar(ruta) -> pd.DataFrame:
    d = pd.read_csv(ruta).sort_values("Time").reset_index(drop=True)
    d = d.rename(columns={"Amount": "monto", "Class": "fraude", "Time": "segundos"})
    d["dia"] = np.where(d["segundos"] < 86_400, 1, 2)
    d["hora"] = (d["segundos"] // 3600) % 24
    d["log_monto"] = np.log1p(d["monto"])
    return d


def modelos() -> dict:
    hgb = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, random_state=42)
    return {
        "Regresión logística": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "Regresión logística con pesos": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
        "Gradient boosting": lambda: HistGradientBoostingClassifier(**hgb),
        "Gradient boosting con pesos": lambda: HistGradientBoostingClassifier(**hgb, class_weight="balanced"),
    }


def isolation_forest(X_tr, X_te) -> np.ndarray:
    """Línea base sin etiquetas: qué tan rara es cada transacción."""
    return -IsolationForest(n_estimators=300, random_state=42).fit(X_tr).score_samples(X_te)


def evaluar_alertas(alerta, fraude, monto, costo_alerta: float) -> dict:
    alerta, fraude, monto = np.asarray(alerta, bool), np.asarray(fraude, bool), np.asarray(monto, float)
    vp = alerta & fraude
    evitado = monto[vp].sum()
    total = monto[fraude].sum()
    costo = costo_alerta * alerta.sum()
    return {"alertas": int(alerta.sum()), "fraudes_detectados": int(vp.sum()),
            "precision": vp.sum() / max(alerta.sum(), 1), "recall": vp.sum() / max(fraude.sum(), 1),
            "monto_fraude_total": total, "monto_evitado": evitado, "pct_monto_evitado": evitado / total if total else np.nan,
            "costo_revision": costo, "ahorro_neto": evitado - costo, "perdida_final": total - evitado + costo}


def ahorro_bootstrap(alerta, fraude, monto, costo_alerta, B=1000, semilla=42) -> tuple[float, float]:
    alerta, fraude, monto = np.asarray(alerta, bool), np.asarray(fraude, bool), np.asarray(monto, float)
    v = np.where(alerta & fraude, monto, 0.0) - np.where(alerta, costo_alerta, 0.0)
    rng = np.random.default_rng(semilla)
    sums = [v[rng.integers(0, len(v), len(v))].sum() for _ in range(B)]
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))


def curva_capacidad(puntaje, fraude, monto, maximos) -> pd.DataFrame:
    """% del monto de fraude que se detiene si solo se pueden revisar N alertas."""
    o = np.argsort(-np.asarray(puntaje))
    f = np.asarray(fraude, bool)[o]
    m = np.asarray(monto, float)[o]
    acum = np.cumsum(np.where(f, m, 0.0))
    total = m[f].sum()
    return pd.DataFrame({"alertas": maximos, "pct_monto_evitado": [acum[k - 1] / total for k in maximos]})


def calibracion(p, y, cortes=(0, 0.01, 0.1, 0.5, 0.9, 1.0001)) -> pd.DataFrame:
    t = pd.DataFrame({"p": p, "y": y})
    t["tramo"] = pd.cut(t["p"], cortes, right=False)
    g = t.groupby("tramo", observed=True).agg(transacciones=("y", "size"), prob_promedio=("p", "mean"), fraude_observado=("y", "mean"))
    return g.reset_index().assign(tramo=lambda x: x["tramo"].astype(str))


def diferencia_bootstrap(alerta_a, alerta_b, fraude, monto, costo_alerta, B=2000, semilla=42) -> tuple[float, float, float]:
    """Ahorro neto de la regla A menos el de la regla B, con intervalo bootstrap pareado
    (las mismas transacciones remuestreadas para ambas reglas)."""
    fraude, monto = np.asarray(fraude, bool), np.asarray(monto, float)

    def valor(alerta):
        alerta = np.asarray(alerta, bool)
        return np.where(alerta & fraude, monto, 0.0) - np.where(alerta, costo_alerta, 0.0)

    v = valor(alerta_a) - valor(alerta_b)
    rng = np.random.default_rng(semilla)
    sums = [v[rng.integers(0, len(v), len(v))].sum() for _ in range(B)]
    return float(v.sum()), float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))
