"""Corre el análisis completo y guarda tablas y figuras. Uso:

    python src/correr.py

Entrenamiento: transacciones del día 1. Prueba: transacciones del día 2 (fuera de tiempo).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fraude as fr  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
COSTO_ALERTA = 5.0   # supuesto: costo de revisar una alerta (analista + molestia al cliente), en euros

AZUL, NARANJA, AQUA, GRIS, TEXTO, TEXTO2 = "#257de0", "#f47230", "#00b894", "#b4b4b4", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 10, "axes.edgecolor": GRIS,
    "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": TEXTO, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def correr(salida=RAIZ, figuras=True) -> dict:
    salida = Path(salida)
    for c in ("tablas", "reports/figuras"):
        (salida / c).mkdir(parents=True, exist_ok=True)
    d = fr.cargar(salida / "data/raw/creditcard.csv")
    tr, te = d[d["dia"] == 1], d[d["dia"] == 2]
    X_tr, X_te, y_tr, y_te = tr[fr.VARIABLES], te[fr.VARIABLES], tr["fraude"], te["fraude"]
    datos = pd.DataFrame([{"conjunto": n, "transacciones": len(x), "fraudes": int(x["fraude"].sum()),
                           "tasa_fraude": x["fraude"].mean(), "monto_fraude": x.loc[x["fraude"] == 1, "monto"].sum(),
                           "monto_total": x["monto"].sum()} for n, x in [("Día 1 (entrenamiento)", tr), ("Día 2 (prueba)", te)]])

    # 1. Comparación de modelos (PR-AUC es la métrica principal con 0.17% de fraude)
    filas, prob = [], {}
    for nombre, hacer in fr.modelos().items():
        p = hacer().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        prob[nombre] = p
        filas.append({"modelo": nombre, "pr_auc": average_precision_score(y_te, p), "roc_auc": roc_auc_score(y_te, p)})
    p_iso = fr.isolation_forest(X_tr, X_te)
    filas.append({"modelo": "Isolation Forest (sin etiquetas)", "pr_auc": average_precision_score(y_te, p_iso), "roc_auc": roc_auc_score(y_te, p_iso)})
    filas.append({"modelo": "Al azar", "pr_auc": y_te.mean(), "roc_auc": 0.5})
    comp = pd.DataFrame(filas).sort_values("pr_auc", ascending=False).reset_index(drop=True)

    elegido = "Gradient boosting"
    p = prob[elegido]
    cal = fr.calibracion(p, y_te.to_numpy())

    # Umbral óptimo en probabilidad, elegido con predicciones fuera de muestra del día 1
    oof = cross_val_predict(fr.modelos()[elegido](), X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                            method="predict_proba")[:, 1]
    grilla = np.r_[np.linspace(0.001, 0.01, 10), np.linspace(0.02, 0.95, 94)]
    u_opt = float(max(grilla, key=lambda t: fr.evaluar_alertas(oof >= t, y_tr, tr["monto"], COSTO_ALERTA)["ahorro_neto"]))

    # 2. Reglas de alerta en el día 2
    monto = te["monto"].to_numpy()
    reglas = {
        "Sin modelo (no se revisa nada)": np.zeros(len(te), bool),
        "Umbral de 0.5 (por defecto)": p >= 0.5,
        f"Umbral optimizado en el día 1 ({u_opt:.3f})": p >= u_opt,
        "Pérdida esperada mayor al costo de revisar": p * monto > COSTO_ALERTA,
        "Pérdida esperada o probabilidad de 0.5 o más": (p * monto > COSTO_ALERTA) | (p >= 0.5),
    }
    filas_r = []
    for nombre, alerta in reglas.items():
        r = fr.evaluar_alertas(alerta, y_te, monto, COSTO_ALERTA)
        lo, hi = fr.ahorro_bootstrap(alerta, y_te, monto, COSTO_ALERTA)
        filas_r.append({"regla": nombre, **r, "ahorro_ic_inf": lo, "ahorro_ic_sup": hi})
    reglas_t = pd.DataFrame(filas_r)
    a_pe = reglas["Pérdida esperada mayor al costo de revisar"]
    dif = {"pe_vs_05": fr.diferencia_bootstrap(a_pe, reglas["Umbral de 0.5 (por defecto)"], y_te, monto, COSTO_ALERTA),
           "pe_vs_umbral_opt": fr.diferencia_bootstrap(a_pe, reglas[f"Umbral optimizado en el día 1 ({u_opt:.3f})"], y_te, monto, COSTO_ALERTA)}

    # Sensibilidad al costo de revisar una alerta
    filas_s = []
    for costo in (1.0, 5.0, 10.0, 25.0):
        r = fr.evaluar_alertas(p * monto > costo, y_te, monto, costo)
        r05 = fr.evaluar_alertas(p >= 0.5, y_te, monto, costo)
        filas_s.append({"costo_por_alerta": costo, "alertas": r["alertas"], "pct_monto_evitado": r["pct_monto_evitado"],
                        "ahorro_neto": r["ahorro_neto"], "ahorro_neto_umbral_05": r05["ahorro_neto"]})
    sens = pd.DataFrame(filas_s)

    # 3. Capacidad limitada del equipo de revisión
    maximos = [25, 50, 75, 100, 150, 200, 300, 500]
    cap = pd.concat([fr.curva_capacidad(p, y_te, monto, maximos).assign(orden="Probabilidad de fraude"),
                     fr.curva_capacidad(p * monto, y_te, monto, maximos).assign(orden="Pérdida esperada (probabilidad × monto)")])

    # Guardar
    T = salida / "tablas"
    datos.to_csv(T / "datos.csv", index=False)
    comp.to_csv(T / "comparacion_modelos.csv", index=False)
    cal.to_csv(T / "calibracion.csv", index=False)
    reglas_t.to_csv(T / "reglas_de_alerta.csv", index=False)
    sens.to_csv(T / "sensibilidad_costo_alerta.csv", index=False)
    cap.to_csv(T / "capacidad_revision.csv", index=False)
    pe = reglas_t.set_index("regla").loc["Pérdida esperada mayor al costo de revisar"]
    comb = reglas_t.set_index("regla").loc["Pérdida esperada o probabilidad de 0.5 o más"]
    p05 = reglas_t.set_index("regla").loc["Umbral de 0.5 (por defecto)"]
    res = {"datos": datos.to_dict(orient="records"), "modelos": comp.to_dict(orient="records"), "umbral_optimo": u_opt,
           "reglas": reglas_t.to_dict(orient="records"), "sensibilidad": sens.to_dict(orient="records"),
           "costo_alerta": COSTO_ALERTA, "diferencias": dif,
           "perdida_esperada": {k: float(pe[k]) for k in ["alertas", "fraudes_detectados", "precision", "recall", "pct_monto_evitado", "ahorro_neto", "monto_fraude_total"]},
           "combinada": {k: float(comb[k]) for k in ["alertas", "fraudes_detectados", "recall", "pct_monto_evitado", "ahorro_neto"]},
           "umbral_05": {k: float(p05[k]) for k in ["alertas", "fraudes_detectados", "precision", "recall", "pct_monto_evitado", "ahorro_neto"]},
           "capacidad_100": cap[cap["alertas"] == 100].set_index("orden")["pct_monto_evitado"].to_dict()}
    json.dump(res, open(T / "resultados.json", "w"), indent=2, ensure_ascii=False, default=float)
    if figuras:
        graficar(salida / "reports/figuras", y_te, prob, p_iso, reglas_t, cap)
    return {"res": res, "datos": datos, "comparacion": comp, "calibracion": cal, "reglas": reglas_t,
            "sensibilidad": sens, "capacidad": cap}


def graficar(dirf, y_te, prob, p_iso, reglas, cap):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for (nombre, p), color in zip([("Gradient boosting", prob["Gradient boosting"]),
                                   ("Regresión logística con pesos", prob["Regresión logística con pesos"]),
                                   ("Isolation Forest (sin etiquetas)", p_iso)], [AZUL, NARANJA, GRIS]):
        pr, rc, _ = precision_recall_curve(y_te, p)
        ax.plot(rc * 100, pr * 100, color=color, lw=2, label=f"{nombre} (PR-AUC {average_precision_score(y_te, p):.2f})")
    ax.set_xlabel("% de los fraudes detectados (recall)")
    ax.set_ylabel("% de alertas que son fraude (precisión)")
    ax.set_title("Precisión y recall en el día 2 (prueba)")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.42, 0.6), fontsize=8.5)
    fig.tight_layout(); fig.savefig(dirf / "precision_recall.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    t = reglas.iloc[1:][::-1]
    ax.barh(t["regla"], t["pct_monto_evitado"] * 100, color=[AZUL if r.startswith("Pérdida esperada mayor") else (AQUA if "o probabilidad" in r else GRIS) for r in t["regla"]], height=0.55)
    for y_, (v, a) in enumerate(zip(t["pct_monto_evitado"] * 100, t["alertas"])):
        ax.text(v + 1, y_, f"{v:.0f}% del monto · {a} alertas", va="center", fontsize=8.5, color=TEXTO2)
    ax.set_xlim(0, 115)
    ax.set_xlabel("% del monto de fraude del día 2 que se detiene")
    ax.set_title("Qué regla de alerta detiene más dinero")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(dirf / "reglas_de_alerta.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (orden, g), color in zip(cap.groupby("orden", sort=False), [GRIS, AZUL]):
        ax.plot(g["alertas"], g["pct_monto_evitado"] * 100, color=color, lw=2, marker="o", ms=4, label=orden)
    ax.set_xlabel("Alertas que el equipo puede revisar en el día")
    ax.set_ylabel("% del monto de fraude detenido")
    ax.set_title("Con pocas manos, ordenar por pérdida esperada")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(dirf / "capacidad_revision.png"); plt.close(fig)


if __name__ == "__main__":
    out = correr()
    print(out["datos"].round(4).to_string())
    print(out["comparacion"].round(3).to_string())
    print(out["calibracion"].round(4).to_string())
    print(out["reglas"].drop(columns=["monto_fraude_total"]).round(3).to_string())
    print(out["sensibilidad"].round(2).to_string())
    print(out["capacidad"].round(3).to_string())
    print(out["res"]["umbral_optimo"], out["res"]["diferencias"])
