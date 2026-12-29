"""Pruebas de validación: discriminación, calibración (backtesting) y estabilidad."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, chi2
from sklearn.metrics import roc_auc_score, roc_curve

# Umbrales del semáforo (criterios de la unidad de validación, definidos antes de mirar resultados)
UMBRAL_PSI = (0.10, 0.25)          # verde < 0.10 ≤ ámbar < 0.25 ≤ rojo
UMBRAL_CAIDA_GINI = (0.10, 0.20)   # caída relativa frente al desarrollo
UMBRAL_REPLICA_GINI = 0.005        # diferencia aceptable de Gini entre réplica y desarrollo


def gini(y, pd_) -> float:
    return 2 * roc_auc_score(y, pd_) - 1


def ks(y, pd_) -> float:
    fpr, tpr, _ = roc_curve(y, pd_)
    return float(np.max(tpr - fpr))


def gini_ic(y, pd_, B: int = 300, semilla: int = 1) -> tuple[float, float]:
    y, pd_ = np.asarray(y), np.asarray(pd_)
    rng = np.random.default_rng(semilla)
    vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        vals.append(gini(y[i], pd_[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def semaforo(valor: float, umbrales: tuple, mayor_es_peor: bool = True) -> str:
    a, r = umbrales
    if not mayor_es_peor:
        valor = -valor
        a, r = -a, -r
    return "Rojo" if valor >= r else ("Ámbar" if valor >= a else "Verde")


def backtesting(df: pd.DataFrame, grupo: str, alfa: float = 0.05) -> pd.DataFrame:
    """Tasa observada frente a PD esperada por grupo, con prueba binomial de una cola
    (¿hay más malos de los esperados?) e intervalo de Jeffreys para la tasa observada."""
    filas = []
    for g, x in df.groupby(grupo, observed=True):
        n, k, esperada = len(x), int(x["malo"].sum()), float(x["pd"].mean())
        p_valor = binomtest(k, n, esperada, alternative="greater").pvalue
        lo, hi = beta.ppf([0.025, 0.975], k + 0.5, n - k + 0.5)
        filas.append({grupo: g, "n": n, "malos": k, "pd_esperada": esperada, "tasa_observada": k / n,
                      "ic_inf": lo, "ic_sup": hi, "p_valor_binomial": p_valor,
                      "resultado": "Subestima" if p_valor < alfa else ("Sobrestima" if hi < esperada else "Adecuada")})
    return pd.DataFrame(filas)


def hosmer_lemeshow(y, pd_, grupos: int = 10) -> tuple[float, float]:
    t = pd.DataFrame({"y": y, "p": pd_})
    t["g"] = pd.qcut(t["p"], grupos, labels=False, duplicates="drop")
    a = t.groupby("g").agg(n=("y", "size"), obs=("y", "sum"), esp=("p", "sum"))
    est = (((a["obs"] - a["esp"]) ** 2) / (a["esp"] * (1 - a["esp"] / a["n"]))).sum()
    return float(est), float(chi2.sf(est, len(a) - 2))


def psi(base: pd.Series, nueva: pd.Series, cortes=None) -> tuple[float, pd.DataFrame]:
    if cortes is None:
        cortes = np.unique(np.quantile(base.dropna(), np.linspace(0, 1, 11)[1:-1]))
    def dist(x):
        t = pd.cut(x, [-np.inf, *cortes, np.inf]).value_counts(normalize=True, sort=False)
        return t
    return _psi(dist(base), dist(nueva))


def psi_categorias(base: pd.Series, nueva: pd.Series) -> tuple[float, pd.DataFrame]:
    return _psi(base.value_counts(normalize=True), nueva.value_counts(normalize=True))


def _psi(e: pd.Series, a: pd.Series) -> tuple[float, pd.DataFrame]:
    t = pd.concat([e.rename("base"), a.rename("nueva")], axis=1).fillna(0)
    t.index = t.index.astype(str)
    eb, an = t["base"].clip(lower=1e-4), t["nueva"].clip(lower=1e-4)
    t["aporte"] = (an - eb) * np.log(an / eb)
    return float(t["aporte"].sum()), t
