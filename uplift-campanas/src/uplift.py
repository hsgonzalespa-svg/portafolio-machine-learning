"""Impacto incremental de campañas (uplift) con un experimento aleatorio.

Datos: experimento de correo de Kevin Hillstrom (MineThatData, 2008): 64,000 clientes
repartidos al azar en tres grupos: correo de productos de hombre, correo de productos de
mujer y sin correo (grupo control). Resultado: visita, compra y gasto en las 2 semanas
siguientes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

BRAZOS = ["control", "hombres", "mujeres"]
NOMBRE_BRAZO = {"control": "Sin correo", "hombres": "Correo de hombre", "mujeres": "Correo de mujer"}
PARAMS_HGB = dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=200, random_state=42)


def cargar(ruta) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(ruta)
    d["brazo"] = d["segment"].map({"No E-Mail": "control", "Mens E-Mail": "hombres", "Womens E-Mail": "mujeres"})
    d = d.rename(columns={"recency": "meses_desde_ultima_compra", "history": "gasto_ultimo_anio",
                          "mens": "compro_hombre", "womens": "compro_mujer", "newbie": "cliente_nuevo",
                          "zip_code": "zona", "channel": "canal", "visit": "visita", "conversion": "compra",
                          "spend": "gasto"})
    d["zona"] = d["zona"].replace({"Surburban": "Suburbana", "Urban": "Urbana", "Rural": "Rural"})
    d["canal"] = d["canal"].replace({"Phone": "Teléfono", "Web": "Web", "Multichannel": "Multicanal"})
    X = pd.get_dummies(d[["meses_desde_ultima_compra", "gasto_ultimo_anio", "compro_hombre", "compro_mujer",
                          "cliente_nuevo", "zona", "canal"]], columns=["zona", "canal"], dtype=float)
    return d, X


# ----------------------------------------------------------------------------
# Validez del experimento e impacto promedio
# ----------------------------------------------------------------------------
def balance(X: pd.DataFrame, brazo: pd.Series) -> pd.DataFrame:
    """Diferencia estandarizada de medias de cada variable contra el control.
    Menos de 0.1 se considera balanceado."""
    filas = []
    c = X[brazo == "control"]
    for b in BRAZOS[1:]:
        t = X[brazo == b]
        for col in X.columns:
            sd = np.sqrt((t[col].var() + c[col].var()) / 2)
            filas.append({"brazo": b, "variable": col, "dif_estandarizada": (t[col].mean() - c[col].mean()) / sd if sd > 0 else 0})
    return pd.DataFrame(filas)


def impacto_promedio(d: pd.DataFrame, resultados=("visita", "compra", "gasto")) -> pd.DataFrame:
    """Diferencia de medias contra el control con intervalo de 95% (aproximación normal)."""
    filas = []
    c = d[d["brazo"] == "control"]
    for b in BRAZOS[1:]:
        t = d[d["brazo"] == b]
        for y in resultados:
            dif = t[y].mean() - c[y].mean()
            ee = np.sqrt(t[y].var() / len(t) + c[y].var() / len(c))
            filas.append({"brazo": b, "resultado": y, "tratados": t[y].mean(), "control": c[y].mean(), "impacto": dif,
                          "ic_inf": dif - 1.96 * ee, "ic_sup": dif + 1.96 * ee, "impacto_relativo": dif / c[y].mean()})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Modelos de uplift
# ----------------------------------------------------------------------------
def t_learner(X_tr, y_tr, t_tr, X_te, modelo="hgb") -> np.ndarray:
    """Dos modelos, uno con tratados y otro con control; uplift = diferencia de probabilidades."""
    hacer = (lambda: HistGradientBoostingClassifier(**PARAMS_HGB)) if modelo == "hgb" else (lambda: LogisticRegression(max_iter=3000))
    m1, m0 = hacer().fit(X_tr[t_tr], y_tr[t_tr]), hacer().fit(X_tr[~t_tr], y_tr[~t_tr])
    return m1.predict_proba(X_te)[:, 1] - m0.predict_proba(X_te)[:, 1]


def s_learner(X_tr, y_tr, brazo_tr, X_te) -> pd.DataFrame:
    """Un solo modelo con el brazo como variable; predice la probabilidad bajo cada brazo."""
    def con_brazo(X, b):
        return X.assign(**{f"brazo_{a}": float(a == b) if isinstance(b, str) else (b == a).astype(float)
                           for a in BRAZOS[1:]})
    m = HistGradientBoostingClassifier(**PARAMS_HGB).fit(con_brazo(X_tr, np.asarray(brazo_tr)), y_tr)
    return pd.DataFrame({b: m.predict_proba(con_brazo(X_te, b))[:, 1] for b in BRAZOS}, index=X_te.index)


def modelo_respuesta(X_tr, y_tr, t_tr, X_te) -> np.ndarray:
    """El enfoque habitual: probabilidad de visitar si recibe el correo (sin mirar al control)."""
    return HistGradientBoostingClassifier(**PARAMS_HGB).fit(X_tr[t_tr], y_tr[t_tr]).predict_proba(X_te)[:, 1]


# ----------------------------------------------------------------------------
# Evaluación: curva Qini y deciles
# ----------------------------------------------------------------------------
def curva_qini(puntaje, y, tratado) -> tuple[np.ndarray, np.ndarray]:
    """Visitas incrementales acumuladas al contactar a los primeros x% según el puntaje."""
    o = np.argsort(-np.asarray(puntaje))
    y, t = np.asarray(y, float)[o], np.asarray(tratado, bool)[o]
    nt, nc = np.cumsum(t), np.cumsum(~t)
    q = np.cumsum(y * t) - np.cumsum(y * ~t) * np.where(nc > 0, nt / np.maximum(nc, 1), 0)
    x = np.arange(1, len(q) + 1) / len(q)
    return x, q


def coef_qini(puntaje, y, tratado) -> float:
    """Área entre la curva Qini y la del azar, como fracción del efecto total (0 = azar)."""
    x, q = curva_qini(puntaje, y, tratado)
    return float((q - x * q[-1]).mean() / q[-1])


def uplift_por_decil(puntaje, y, tratado, n=10) -> pd.DataFrame:
    dec = pd.qcut(pd.Series(puntaje).rank(method="first", ascending=False), n, labels=False) + 1
    df = pd.DataFrame({"decil": dec, "y": np.asarray(y, float), "t": np.asarray(tratado, bool), "pred": np.asarray(puntaje)})
    g = df.groupby("decil").apply(lambda s: pd.Series({
        "clientes": len(s), "tasa_tratados": s.loc[s.t, "y"].mean(), "tasa_control": s.loc[~s.t, "y"].mean(),
        "uplift_predicho": s["pred"].mean()}), include_groups=False)
    g["uplift_real"] = g["tasa_tratados"] - g["tasa_control"]
    return g.reset_index()


# ----------------------------------------------------------------------------
# Valor de una política con el experimento (sin sesgo, ponderando por 1/probabilidad)
# ----------------------------------------------------------------------------
def valor_politica(politica, brazo_real, y, prob_brazo: float = 1 / 3, costo_por_correo: float = 0.0,
                   margen: float = 1.0, B: int = 0, semilla: int = 42):
    """Promedio por cliente de margen × y − costo si a cada cliente se le aplicara `politica`.
    Usa solo a los clientes del experimento cuyo brazo real coincide con el de la política,
    ponderados por 1/probabilidad de haber caído en ese brazo."""
    politica, brazo_real, y = np.asarray(politica), np.asarray(brazo_real), np.asarray(y, float)
    coincide = (politica == brazo_real) / prob_brazo
    v = (margen * y - np.where(politica != "control", costo_por_correo, 0.0)) * coincide
    if B == 0:
        return float(v.mean())
    rng = np.random.default_rng(semilla)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def top_k(puntaje, fraccion: float) -> np.ndarray:
    k = int(round(fraccion * len(puntaje)))
    sel = np.zeros(len(puntaje), bool)
    sel[np.argsort(-np.asarray(puntaje))[:k]] = True
    return sel
