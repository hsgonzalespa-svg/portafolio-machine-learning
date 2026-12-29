"""EQUIPO DESARROLLADOR (rol simulado en este proyecto).

Construye un scorecard de admisión para préstamos de consumo a 36 meses y deja un
"paquete de entrega" para validación: la especificación del modelo (tramos, WoE,
coeficientes y escala), la muestra puntuada y las métricas que el equipo reporta.

Uso:
    python src/desarrollo/modelo_admision.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[2]
ENTREGA = RAIZ / "entrega_desarrollo"

PERIODO_DESARROLLO = ("2010-01-01", "2012-12-31")
NUMERICAS = ["ingreso_anual", "dti", "uso_revolvente", "cuota_ingreso", "antiguedad_crediticia_anios",
             "cuentas_abiertas", "cuentas_totales", "hipotecas", "monto"]
CATEGORICAS = ["grado", "antiguedad_laboral", "vivienda", "proposito", "verificacion_ingreso"]
ESCALA = {"puntaje_base": 600, "odds_base": 20.0, "pdo": 20.0}


def preparar(ruta) -> pd.DataFrame:
    d = pd.read_csv(ruta)  # el índice queda como número de fila del archivo
    d = d[(d["term"].str.strip() == "36 months") & (d["application_type"] == "INDIVIDUAL")].copy()
    d["fecha"] = pd.to_datetime(d["issue_d"], format="%b-%Y")
    d["malo"] = (d["loan_status"] == "Charged Off").astype(int)
    inicio = pd.to_datetime(d["earliest_cr_line"], format="%b-%Y")
    d["antiguedad_crediticia_anios"] = (d["fecha"] - inicio).dt.days / 365.25
    d["cuota_ingreso"] = d["installment"] * 12 / d["annual_inc"].replace(0, np.nan)
    d = d.rename(columns={"annual_inc": "ingreso_anual", "revol_util": "uso_revolvente", "open_acc": "cuentas_abiertas",
                          "total_acc": "cuentas_totales", "mort_acc": "hipotecas", "loan_amnt": "monto",
                          "grade": "grado", "emp_length": "antiguedad_laboral", "home_ownership": "vivienda",
                          "purpose": "proposito", "verification_status": "verificacion_ingreso"})
    d["vivienda"] = d["vivienda"].replace({"NONE": "OTHER", "ANY": "OTHER"})
    d["antiguedad_laboral"] = d["antiguedad_laboral"].fillna("Sin dato")
    d["id"] = d.index  # número de fila en el archivo fuente
    return d


def tramos_numerica(x: pd.Series, y: pd.Series, n: int = 6) -> list:
    """Cortes por cuantiles; se fusionan tramos vecinos hasta que el WoE sea monótono."""
    cortes = sorted(set(np.nanquantile(x, np.linspace(0, 1, n + 1)[1:-1]).round(4)))
    while len(cortes) > 1:
        t = pd.cut(x, [-np.inf] + cortes + [np.inf])
        tasa = y.groupby(t, observed=False).mean().to_numpy()
        dif = np.diff(tasa)
        if np.all(dif >= 0) or np.all(dif <= 0):
            break
        i = int(np.argmin(np.abs(dif)))  # fusiona el par más parecido
        cortes.pop(i)
    return [float(c) for c in cortes]


def woe_tabla(etiqueta: pd.Series, y: pd.Series) -> dict:
    g = pd.DataFrame({"e": etiqueta.astype(str), "y": y}).groupby("e")["y"].agg(["sum", "count"])
    malos = g["sum"] + 0.5
    buenos = g["count"] - g["sum"] + 0.5
    return (np.log((buenos / buenos.sum()) / (malos / malos.sum()))).round(6).to_dict()


def etiqueta_numerica(x: pd.Series, cortes: list) -> pd.Series:
    t = pd.cut(x, [-np.inf] + cortes + [np.inf], labels=False).astype("float")
    return t.map(lambda v: "Sin dato" if np.isnan(v) else f"T{int(v)}")


def etiqueta_categorica(x: pd.Series, grupos: dict) -> pd.Series:
    return x.astype(str).map(lambda v: grupos.get(v, "Otros"))


def grupos_categorica(x: pd.Series, minimo: float = 0.02) -> dict:
    frec = x.astype(str).value_counts(normalize=True)
    return {k: (k if v >= minimo else "Otros") for k, v in frec.items()}


def metricas(y, pd_) -> dict:
    auc = roc_auc_score(y, pd_)
    fpr, tpr, _ = roc_curve(y, pd_)
    return {"gini": 2 * auc - 1, "ks": float(np.max(tpr - fpr))}


def main():
    d = preparar(RAIZ / "data/raw/lending_club_loan_two.csv")
    dev = d[(d["fecha"] >= PERIODO_DESARROLLO[0]) & (d["fecha"] <= PERIODO_DESARROLLO[1])]
    train, test = train_test_split(dev, test_size=0.3, stratify=dev["malo"], random_state=7)

    spec = {"escala": ESCALA, "periodo_desarrollo": PERIODO_DESARROLLO, "variables": {}}
    X_tr, X_te = pd.DataFrame(index=train.index), pd.DataFrame(index=test.index)
    for v in NUMERICAS:
        cortes = tramos_numerica(train[v], train["malo"])
        e_tr = etiqueta_numerica(train[v], cortes)
        woe = woe_tabla(e_tr, train["malo"])
        spec["variables"][v] = {"tipo": "numerica", "cortes": cortes, "woe": woe}
    for v in CATEGORICAS:
        grupos = grupos_categorica(train[v])
        e_tr = etiqueta_categorica(train[v], grupos)
        woe = woe_tabla(e_tr, train["malo"])
        spec["variables"][v] = {"tipo": "categorica", "grupos": grupos, "woe": woe}

    def transformar(df):
        out = pd.DataFrame(index=df.index)
        for v, s in spec["variables"].items():
            e = etiqueta_numerica(df[v], s["cortes"]) if s["tipo"] == "numerica" else etiqueta_categorica(df[v], s["grupos"])
            out[v] = e.map(s["woe"]).fillna(0.0)
        return out

    X_tr, X_te = transformar(train), transformar(test)
    iv = {}
    for v in spec["variables"]:
        e = X_tr[v]
        t = pd.DataFrame({"w": e, "y": train["malo"]}).groupby("w")["y"].agg(["sum", "count"])
        b = (t["count"] - t["sum"]) / (train["malo"] == 0).sum()
        m = t["sum"] / train["malo"].sum()
        iv[v] = float(((b - m) * t.index.to_series()).sum())
    elegidas = [v for v, val in sorted(iv.items(), key=lambda kv: -kv[1]) if val >= 0.02]
    lr = LogisticRegression(alpha=1e-6, max_iter=5000).fit(X_tr[elegidas], train["malo"])
    # Convención WoE (alto = seguro): coeficientes negativos sobre la probabilidad de malo
    spec["variables_modelo"] = elegidas
    spec["coeficientes"] = {v: float(c) for v, c in zip(elegidas, lr.coef_[0])}
    spec["intercepto"] = float(lr.intercept_[0])
    spec["iv"] = iv

    def puntuar(X):
        logit = spec["intercepto"] + X[elegidas].to_numpy() @ np.array([spec["coeficientes"][v] for v in elegidas])
        pd_ = 1 / (1 + np.exp(-logit))
        factor = ESCALA["pdo"] / np.log(2)
        offset = ESCALA["puntaje_base"] - factor * np.log(ESCALA["odds_base"])
        puntaje = offset + factor * (-logit)  # odds de bueno = exp(-logit)
        return pd_, np.round(puntaje, 2)

    salida = []
    for nombre, df, X in [("entrenamiento", train, X_tr), ("prueba", test, X_te)]:
        p, s = puntuar(X)
        salida.append(pd.DataFrame({"id": df["id"], "muestra": nombre, "pd": p, "puntaje": s, "malo": df["malo"]}))
    puntuados = pd.concat(salida)

    reporte = {m: metricas(g["malo"], g["pd"]) for m, g in puntuados.groupby("muestra")}
    reporte["n"] = {m: int(len(g)) for m, g in puntuados.groupby("muestra")}
    reporte["tasa_malos"] = {m: float(g["malo"].mean()) for m, g in puntuados.groupby("muestra")}

    ENTREGA.mkdir(exist_ok=True)
    json.dump(spec, open(ENTREGA / "especificacion_modelo.json", "w"), indent=2, ensure_ascii=False)
    json.dump(reporte, open(ENTREGA / "metricas_reportadas.json", "w"), indent=2)
    puntuados.to_csv(ENTREGA / "muestra_puntuada.csv.gz", index=False)
    print(json.dumps(reporte, indent=2))
    print(elegidas)
    print({v: round(iv[v], 3) for v in elegidas})


if __name__ == "__main__":
    main()
