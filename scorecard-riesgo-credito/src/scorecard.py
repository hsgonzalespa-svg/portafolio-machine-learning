"""Scorecard de riesgo de crédito: binning monótono, WoE, IV, regresión logística,
tabla de puntaje, métricas (Gini, KS), puntos de corte y monitoreo con PSI.

Todo el módulo usa la convención clásica de scorecards:
    WoE = ln(% de buenos en el tramo / % de malos en el tramo)
Un WoE alto significa un tramo más seguro, y un puntaje alto, un cliente más seguro.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

OBJETIVO = "malo"

# Nombres en español de las columnas del dataset público "Give Me Some Credit"
RENOMBRAR = {
    "SeriousDlqin2yrs": OBJETIVO,
    "RevolvingUtilizationOfUnsecuredLines": "uso_lineas_revolventes",
    "age": "edad",
    "NumberOfTime30-59DaysPastDueNotWorse": "atrasos_30_59",
    "DebtRatio": "ratio_deuda_ingreso",
    "MonthlyIncome": "ingreso_mensual",
    "NumberOfOpenCreditLinesAndLoans": "lineas_y_creditos_abiertos",
    "NumberOfTimes90DaysLate": "atrasos_90_mas",
    "NumberRealEstateLoansOrLines": "creditos_hipotecarios",
    "NumberOfTime60-89DaysPastDueNotWorse": "atrasos_60_89",
    "NumberOfDependents": "dependientes",
}
VARIABLES = [v for v in RENOMBRAR.values() if v != OBJETIVO]
ETIQUETAS = {
    "uso_lineas_revolventes": "Uso de líneas revolventes",
    "edad": "Edad",
    "atrasos_30_59": "Atrasos de 30 a 59 días",
    "ratio_deuda_ingreso": "Deuda sobre ingreso",
    "ingreso_mensual": "Ingreso mensual",
    "lineas_y_creditos_abiertos": "Líneas y créditos abiertos",
    "atrasos_90_mas": "Atrasos de 90 días o más",
    "creditos_hipotecarios": "Créditos hipotecarios",
    "atrasos_60_89": "Atrasos de 60 a 89 días",
    "dependientes": "Dependientes",
}
ATRASOS = ["atrasos_30_59", "atrasos_60_89", "atrasos_90_mas"]
CODIGOS_ATRASO = (96, 98)  # códigos de relleno del dataset, no conteos reales

SIN_DATO = "Sin dato"
CODIGO = "Código 96/98"
SIN_INGRESO = "Sin ingreso declarado"


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def cargar(ruta: str) -> pd.DataFrame:
    """Lee el archivo original, renombra columnas y aplica la limpieza mínima."""
    df = pd.read_csv(ruta, index_col=0).rename(columns=RENOMBRAR)
    df.index.name = "id"
    df = df[df["edad"] > 0].copy()  # una sola fila con edad 0
    # Cuando no hay ingreso, la columna DebtRatio guarda el monto de deuda y no un
    # ratio: se marca como dato especial en vez de mezclarlo con ratios reales.
    df["ratio_deuda_ingreso"] = df["ratio_deuda_ingreso"].where(df["ingreso_mensual"].notna())
    return df


def especiales_de(variable: str) -> tuple:
    return CODIGOS_ATRASO if variable in ATRASOS else ()


def nombre_sin_dato(variable: str) -> str:
    return SIN_INGRESO if variable == "ratio_deuda_ingreso" else SIN_DATO


# ----------------------------------------------------------------------------
# Binning monótono y WoE
# ----------------------------------------------------------------------------
@dataclass
class Binning:
    variable: str
    cortes: list  # límites internos; tramos (-inf, c1], (c1, c2], ..., (ck, inf)
    especiales: tuple = ()
    tabla: pd.DataFrame = field(default=None, repr=False)

    @property
    def iv(self) -> float:
        return float(self.tabla["iv"].sum())

    def etiquetas(self, x: pd.Series) -> pd.Series:
        """Asigna cada valor a su tramo (texto)."""
        x = pd.Series(x)
        nombres = _nombres_tramos(self.cortes)
        idx = np.searchsorted(np.asarray(self.cortes, dtype=float), x.to_numpy(dtype=float), side="left")
        out = pd.Series(np.array(nombres, dtype=object)[np.clip(idx, 0, len(nombres) - 1)], index=x.index)
        out[x.isna()] = nombre_sin_dato(self.variable)
        if self.especiales:
            out[x.isin(self.especiales)] = CODIGO
        return out

    def woe(self, x: pd.Series) -> pd.Series:
        mapa = self.tabla.set_index("tramo")["woe"]
        et = self.etiquetas(x)
        # un tramo especial que no apareció en entrenamiento recibe WoE 0 (neutral)
        return et.map(mapa).fillna(0.0).astype(float)


def _nombres_tramos(cortes) -> list:
    if len(cortes) == 0:
        return ["Todos"]
    f = lambda v: f"{v:,.4g}"
    nombres = [f"<= {f(cortes[0])}"]
    for a, b in zip(cortes[:-1], cortes[1:]):
        nombres.append(f"({f(a)}, {f(b)}]")
    nombres.append(f"> {f(cortes[-1])}")
    return nombres


def _tabla_woe(etiquetas: pd.Series, y: pd.Series, orden: list, suavizado: float = 0.5) -> pd.DataFrame:
    g = pd.DataFrame({"tramo": etiquetas.to_numpy(), "y": y.to_numpy()})
    t = g.groupby("tramo", sort=False)["y"].agg(clientes="size", malos="sum")
    t["buenos"] = t["clientes"] - t["malos"]
    t = t.reindex([o for o in orden if o in t.index])
    tot_b, tot_m = t["buenos"].sum(), t["malos"].sum()
    pb = (t["buenos"] + suavizado) / (tot_b + suavizado * len(t))
    pm = (t["malos"] + suavizado) / (tot_m + suavizado * len(t))
    t["pct_clientes"] = t["clientes"] / t["clientes"].sum()
    t["tasa_malos"] = t["malos"] / t["clientes"]
    t["woe"] = np.log(pb / pm)
    t["iv"] = (pb - pm) * t["woe"]
    return t.reset_index()


def binning_monotono(x: pd.Series, y: pd.Series, variable: str | None = None, max_tramos: int = 6,
                     min_pct: float = 0.03, n_previos: int = 20) -> Binning:
    """Tramos con tasa de malos monótona, al menos `min_pct` de los clientes cada uno
    y como máximo `max_tramos`. Los nulos y los códigos especiales van en tramos aparte."""
    variable = variable or x.name
    especiales = especiales_de(variable)
    normal = x.notna() & ~x.isin(especiales)
    xs, ys = x[normal].astype(float), y[normal].astype(int)
    n_total = len(xs)

    unicos = np.unique(xs)
    if len(unicos) <= n_previos:
        cortes = list(unicos[:-1])
    else:
        cortes = list(np.unique(np.quantile(xs, np.linspace(0, 1, n_previos + 1)[1:-1], method="lower")))
        cortes = [c for c in cortes if c < unicos[-1]]

    rho = spearmanr(xs, ys).statistic
    sentido = 1 if (np.isnan(rho) or rho >= 0) else -1

    def stats(cs):
        idx = np.searchsorted(np.asarray(cs, dtype=float), xs.to_numpy(), side="left")
        n = np.bincount(idx, minlength=len(cs) + 1).astype(float)
        m = np.bincount(idx, weights=ys.to_numpy(), minlength=len(cs) + 1)
        return n, m

    while cortes:
        n, m = stats(cortes)
        tasa = np.where(n > 0, m / np.maximum(n, 1), 0)
        dif = np.diff(tasa) * sentido  # debe ser > 0 entre tramos vecinos
        pequenos = n < min_pct * n_total
        violaciones = np.where(dif <= 0)[0]
        if len(violaciones) == 0 and not pequenos.any() and len(cortes) + 1 <= max_tramos:
            break
        if len(violaciones):
            # une la pareja que más rompe la monotonía
            i = violaciones[np.argmin(dif[violaciones])]
        elif pequenos.any():
            j = int(np.argmin(np.where(pequenos, n, np.inf)))
            if j == 0:
                i = 0
            elif j == len(n) - 1:
                i = j - 1
            else:
                i = j - 1 if abs(tasa[j] - tasa[j - 1]) <= abs(tasa[j + 1] - tasa[j]) else j
        else:
            i = int(np.argmin(np.abs(np.diff(tasa))))  # une los tramos más parecidos
        del cortes[i]

    b = Binning(variable=variable, cortes=[float(c) for c in cortes], especiales=especiales)
    orden = _nombres_tramos(b.cortes) + [nombre_sin_dato(variable), CODIGO]
    b.tabla = _tabla_woe(b.etiquetas(x), y, orden)
    b.tabla.insert(0, "variable", variable)
    return b


def ajustar_binnings(df: pd.DataFrame, variables=VARIABLES, **kw) -> dict:
    return {v: binning_monotono(df[v], df[OBJETIVO], v, **kw) for v in variables}


def tabla_iv(binnings: dict) -> pd.DataFrame:
    t = pd.DataFrame({"variable": list(binnings), "iv": [b.iv for b in binnings.values()],
                      "tramos": [len(b.tabla) for b in binnings.values()]})
    t["poder"] = pd.cut(t["iv"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                        labels=["Sin poder", "Débil", "Medio", "Fuerte", "Muy fuerte (revisar)"])
    return t.sort_values("iv", ascending=False).reset_index(drop=True)


def transformar_woe(df: pd.DataFrame, binnings: dict, variables) -> pd.DataFrame:
    return pd.DataFrame({v: binnings[v].woe(df[v]) for v in variables}, index=df.index)


def logistica_sin_penalizacion(**kw) -> LogisticRegression:
    """Regresión logística sin regularización, compatible con versiones viejas y nuevas
    de scikit-learn (desde la 1.8 se usa `alpha`; antes, `penalty=None`)."""
    try:
        return LogisticRegression(alpha=0.0, **kw)
    except TypeError:
        return LogisticRegression(penalty=None, **kw)


# ----------------------------------------------------------------------------
# Selección de variables y modelo
# ----------------------------------------------------------------------------
def seleccionar_variables(woe_train: pd.DataFrame, iv: pd.DataFrame, iv_min: float = 0.02,
                          corr_max: float = 0.6) -> tuple[list, pd.DataFrame]:
    """Quita variables con IV bajo y, entre pares muy correlacionados, la de menor IV."""
    registro = []
    candidatas = [v for v in iv["variable"] if iv.set_index("variable").loc[v, "iv"] >= iv_min]
    for v in iv["variable"]:
        if v not in candidatas:
            registro.append((v, f"IV menor a {iv_min}"))
    corr = woe_train[candidatas].corr().abs()
    elegidas = []
    for v in candidatas:  # ya vienen ordenadas de mayor a menor IV
        choque = [e for e in elegidas if corr.loc[v, e] > corr_max]
        if choque:
            registro.append((v, f"correlación {corr.loc[v, choque[0]]:.2f} con {choque[0]} (mayor IV)"))
        else:
            elegidas.append(v)
    return elegidas, pd.DataFrame(registro, columns=["variable", "motivo_exclusion"])


def valores_p(lr: LogisticRegression, X: pd.DataFrame) -> pd.Series:
    """Valores p de Wald de cada coeficiente (la matriz de covarianza sale de la inversa
    de la información de Fisher, como en statsmodels)."""
    from scipy.stats import norm
    Xc = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    p = lr.predict_proba(X)[:, 1]
    w = p * (1 - p)
    cov = np.linalg.inv((Xc * w[:, None]).T @ Xc)
    beta = np.concatenate([lr.intercept_, lr.coef_[0]])
    z = beta / np.sqrt(np.diag(cov))
    return pd.Series(2 * norm.sf(np.abs(z)), index=["intercepto"] + list(X.columns))


def ajustar_logistica(woe_train: pd.DataFrame, y: pd.Series, variables: list,
                      p_max: float = 0.05) -> tuple[LogisticRegression, list, pd.DataFrame]:
    """Regresión logística sobre WoE. Con WoE = ln(buenos/malos) todos los coeficientes
    deben ser negativos. Se saca, de a una, la variable con signo contrario o con valor p
    mayor a `p_max`, y se vuelve a ajustar."""
    vars_ = list(variables)
    excluidas = []
    while True:
        lr = logistica_sin_penalizacion(max_iter=2000)
        lr.fit(woe_train[vars_], y)
        coef = pd.Series(lr.coef_[0], index=vars_)
        pv = valores_p(lr, woe_train[vars_]).drop("intercepto")
        if (coef >= 0).any():
            v = coef.idxmax()
            excluidas.append((v, f"coeficiente con signo contrario ({coef[v]:+.3f}): la variable "
                                 "cambia de sentido junto a las demás"))
        elif (pv > p_max).any():
            v = pv.idxmax()
            excluidas.append((v, f"no aporta junto a las demás (valor p {pv[v]:.2f})"))
        else:
            return lr, vars_, pd.DataFrame(excluidas, columns=["variable", "motivo_exclusion"])
        vars_.remove(v)


# ----------------------------------------------------------------------------
# Tabla de puntaje
# ----------------------------------------------------------------------------
@dataclass
class Escala:
    puntos_base: float = 600.0   # puntaje que corresponde a...
    odds_base: float = 50.0      # ...50 buenos por cada malo
    pdo: float = 20.0            # puntos para duplicar los odds

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.puntos_base - self.factor * np.log(self.odds_base)

    def puntaje_desde_pd(self, pd_: np.ndarray) -> np.ndarray:
        pd_ = np.clip(pd_, 1e-9, 1 - 1e-9)
        return self.offset + self.factor * np.log((1 - pd_) / pd_)

    def pd_desde_puntaje(self, s: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp((np.asarray(s, dtype=float) - self.offset) / self.factor))


def tabla_puntaje(lr: LogisticRegression, variables: list, binnings: dict, escala: Escala = Escala()) -> pd.DataFrame:
    """Puntos por tramo: puntos = -(b_i * WoE_ij + b0/n) * factor + offset/n, redondeado."""
    n = len(variables)
    b0 = lr.intercept_[0]
    filas = []
    for v, b in zip(variables, lr.coef_[0]):
        t = binnings[v].tabla
        for _, r in t.iterrows():
            pts = -(b * r["woe"] + b0 / n) * escala.factor + escala.offset / n
            filas.append({"variable": v, "tramo": r["tramo"], "clientes": int(r["clientes"]),
                          "pct_clientes": r["pct_clientes"], "tasa_malos": r["tasa_malos"],
                          "woe": r["woe"], "coeficiente": b, "puntos": int(round(pts))})
    return pd.DataFrame(filas)


def puntuar(df: pd.DataFrame, tabla: pd.DataFrame, binnings: dict) -> pd.Series:
    """Suma los puntos de cada tramo. Es lo que haría el sistema del banco al evaluar."""
    total = pd.Series(0, index=df.index, dtype=int)
    for v, t in tabla.groupby("variable", sort=False):
        mapa = t.set_index("tramo")["puntos"]
        et = binnings[v].etiquetas(df[v])
        neutro = int(round(t["puntos"].median()))
        total += et.map(mapa).fillna(neutro).astype(int)
    return total


# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------
def ks(y, riesgo) -> float:
    fpr, tpr, _ = roc_curve(y, riesgo)
    return float(np.max(tpr - fpr))


def metricas(y, riesgo) -> dict:
    """`riesgo` crece con la probabilidad de ser malo (usar -puntaje si es un puntaje)."""
    auc = roc_auc_score(y, riesgo)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks(y, riesgo)}


def gini_bootstrap(y, riesgo, n: int = 500, semilla: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(semilla)
    y, riesgo = np.asarray(y), np.asarray(riesgo)
    g = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        g.append(2 * roc_auc_score(y[i], riesgo[i]) - 1)
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def bandas_puntaje(puntaje: pd.Series, y: pd.Series, escala: Escala, n: int = 10) -> pd.DataFrame:
    """Deciles de puntaje: mora observada vs. la que promete la escala."""
    b = pd.qcut(puntaje.rank(method="first"), n, labels=False) + 1
    t = pd.DataFrame({"banda": b, "puntaje": puntaje, "malo": y}).groupby("banda").agg(
        puntaje_min=("puntaje", "min"), puntaje_max=("puntaje", "max"), clientes=("malo", "size"),
        malos=("malo", "sum"), tasa_malos=("malo", "mean"), puntaje_medio=("puntaje", "mean"))
    t["pd_esperada"] = escala.pd_desde_puntaje(t["puntaje_medio"])
    return t.drop(columns="puntaje_medio").reset_index()


# ----------------------------------------------------------------------------
# Puntos de corte
# ----------------------------------------------------------------------------
def tabla_cortes(puntaje: pd.Series, y: pd.Series, cortes=None, ganancia_bueno: float = 1.0,
                 perdida_malo: float = 8.0) -> pd.DataFrame:
    """Para cada corte (se aprueba si puntaje >= corte): aprobación, mora de los aprobados,
    malos evitados y ganancia por cada 1,000 solicitudes con los supuestos dados."""
    if cortes is None:
        cortes = np.arange(int(puntaje.quantile(0.01) // 10 * 10), int(puntaje.quantile(0.99)) + 10, 10)
    y = np.asarray(y)
    s = np.asarray(puntaje)
    filas = []
    for c in cortes:
        ap = s >= c
        n_ap = ap.sum()
        malos_ap = y[ap].sum()
        buenos_ap = n_ap - malos_ap
        filas.append({"corte": int(c), "aprobacion": n_ap / len(s),
                      "mora_aprobados": malos_ap / n_ap if n_ap else np.nan,
                      "malos_evitados": 1 - malos_ap / y.sum(),
                      "buenos_rechazados": 1 - buenos_ap / (len(y) - y.sum()),
                      "ganancia_por_mil": (buenos_ap * ganancia_bueno - malos_ap * perdida_malo) / len(s) * 1000})
    return pd.DataFrame(filas)


def corte_por_segmento(puntaje: pd.Series, y: pd.Series, segmento: pd.Series, pd_equilibrio: float,
                       escala: Escala) -> pd.DataFrame:
    """Recalibra la mora de cada segmento contra el puntaje (logística de 1 variable) y
    busca el puntaje donde la PD del segmento llega al punto de equilibrio. Si el
    scorecard está bien calibrado en todos los segmentos, todos los cortes coinciden."""
    filas = []
    for seg, idx in segmento.groupby(segmento).groups.items():
        s = puntaje.loc[idx].to_numpy(dtype=float).reshape(-1, 1)
        yy = y.loc[idx].to_numpy()
        lr = logistica_sin_penalizacion(max_iter=1000).fit((s - escala.offset) / escala.factor, yy)
        a, b = lr.intercept_[0], lr.coef_[0][0]
        logit_eq = np.log(pd_equilibrio / (1 - pd_equilibrio))
        corte = escala.offset + escala.factor * (logit_eq - a) / b
        filas.append({"segmento": seg, "clientes": len(idx), "mora": yy.mean(),
                      "corte_segmento": corte, "corte_general": float(escala.puntaje_desde_pd(np.array([pd_equilibrio]))[0])})
    t = pd.DataFrame(filas)
    t["diferencia_puntos"] = t["corte_segmento"] - t["corte_general"]
    return t


# ----------------------------------------------------------------------------
# Monitoreo: PSI y estabilidad por variable
# ----------------------------------------------------------------------------
def psi(esperado: pd.Series, actual: pd.Series, tramos=None, n: int = 10) -> tuple[float, pd.DataFrame]:
    """Population Stability Index entre la población de desarrollo y una nueva."""
    if tramos is None:
        tramos = np.unique(np.quantile(esperado, np.linspace(0, 1, n + 1)))
        tramos[0], tramos[-1] = -np.inf, np.inf
    e = pd.cut(esperado, tramos, include_lowest=True).value_counts(normalize=True, sort=False)
    a = pd.cut(actual, tramos, include_lowest=True).value_counts(normalize=True, sort=False)
    return _psi_desde_distribuciones(e, a)


def _psi_desde_distribuciones(e: pd.Series, a: pd.Series) -> tuple[float, pd.DataFrame]:
    t = pd.DataFrame({"esperado": e, "actual": a}).fillna(0)
    eps = 1e-4
    pe, pa = t["esperado"].clip(lower=eps), t["actual"].clip(lower=eps)
    t["psi"] = (pa - pe) * np.log(pa / pe)
    return float(t["psi"].sum()), t


def psi_por_variable(base: pd.DataFrame, nueva: pd.DataFrame, binnings: dict, variables: list) -> pd.DataFrame:
    """Estabilidad de cada variable (CSI) usando los mismos tramos del scorecard."""
    filas = []
    for v in variables:
        e = binnings[v].etiquetas(base[v]).value_counts(normalize=True)
        a = binnings[v].etiquetas(nueva[v]).value_counts(normalize=True)
        val, _ = _psi_desde_distribuciones(e, a)
        filas.append({"variable": v, "psi": val})
    t = pd.DataFrame(filas)
    t["semaforo"] = semaforo(t["psi"])
    return t.sort_values("psi", ascending=False).reset_index(drop=True)


def semaforo(valores) -> pd.Series:
    return pd.cut(pd.Series(valores), [-np.inf, 0.10, 0.25, np.inf], labels=["Estable", "Vigilar", "Alerta"]).astype(str)


# ----------------------------------------------------------------------------
# Exportar el scorecard a SQL
# ----------------------------------------------------------------------------
def a_sql(tabla: pd.DataFrame, binnings: dict, tabla_origen: str = "solicitudes") -> str:
    """Genera una consulta SQL que calcula el mismo puntaje, lista para el motor de decisión."""
    partes = []
    for v, t in tabla.groupby("variable", sort=False):
        b = binnings[v]
        pts = t.set_index("tramo")["puntos"]
        neutro = int(round(t["puntos"].median()))
        casos = []
        sin = nombre_sin_dato(v)
        if v == "ratio_deuda_ingreso":
            casos.append(f"WHEN ingreso_mensual IS NULL THEN {int(pts.get(sin, neutro))}")
        casos.append(f"WHEN {v} IS NULL THEN {int(pts.get(sin, neutro))}")
        if b.especiales:
            lista = ", ".join(str(int(c)) for c in b.especiales)
            casos.append(f"WHEN {v} IN ({lista}) THEN {int(pts.get(CODIGO, neutro))}")
        nombres = _nombres_tramos(b.cortes)
        for c, nom in zip(b.cortes, nombres):
            casos.append(f"WHEN {v} <= {c!r} THEN {int(pts.get(nom, neutro))}")
        casos.append(f"ELSE {int(pts.get(nombres[-1], neutro))}")
        partes.append("    CASE " + "\n         ".join(casos) + f"\n    END AS pts_{v}")
    columnas = ",\n".join(partes)
    suma = " + ".join(f"pts_{v}" for v in tabla["variable"].unique())
    return (f"-- Scorecard de riesgo de crédito generado por src/scorecard.py\n"
            f"WITH puntos AS (\n  SELECT id,\n{columnas}\n  FROM {tabla_origen}\n)\n"
            f"SELECT id, {suma} AS puntaje\nFROM puntos;\n")
