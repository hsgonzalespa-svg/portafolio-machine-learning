"""Corre la validación independiente completa y guarda tablas, figuras y resultados.

    python src/desarrollo/modelo_admision.py      # genera el paquete del equipo desarrollador
    python src/validacion/correr_validacion.py    # validación independiente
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
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pruebas as pr  # noqa: E402
import replica as rp  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
T, F = RAIZ / "tablas", RAIZ / "reports/figuras"
OOT = {"Fuera de tiempo 2013": ("2013-01-01", "2013-12-31"), "Fuera de tiempo 2014": ("2014-01-01", "2014-12-31")}

AZUL, NARANJA, AQUA, GRIS, ROJO, TEXTO, TEXTO2 = "#257de0", "#f47230", "#00b894", "#b4b4b4", "#d63031", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 10, "axes.edgecolor": GRIS, "axes.labelcolor": TEXTO2,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlecolor": TEXTO, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def correr(figuras: bool = True) -> dict:
    T.mkdir(exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    spec, reporte, entregada = rp.cargar_entrega()
    base = rp.base_desde_fuente()
    crudo_filas = int(pd.read_csv(RAIZ / "data/raw/lending_club_loan_two.csv", usecols=["loan_status"]).shape[0])
    estados = pd.read_csv(RAIZ / "data/raw/lending_club_loan_two.csv", usecols=["loan_status"])["loan_status"].value_counts().to_dict()
    vars_m = spec["variables_modelo"]
    res: dict = {}

    # ------------------------------------------------------------------ 1. Datos
    ini, fin = spec["periodo_desarrollo"]
    dev_val = base[(base["fecha"] >= ini) & (base["fecha"] <= fin)]
    res["datos"] = {"filas_fuente": crudo_filas, "filas_36m_individual": int(len(base)),
                    "muestra_desarrollo_reconstruida": int(len(dev_val)),
                    "muestra_desarrollo_entregada": int(len(entregada)),
                    "mismos_ids": bool(set(dev_val["id"]) == set(entregada["id"])),
                    "estados_del_credito": estados}
    base["trimestre"] = base["fecha"].dt.to_period("Q")
    cosechas = base.groupby("trimestre").agg(creditos=("malo", "size"), tasa_malos=("malo", "mean")).reset_index()
    cosechas["trimestre"] = cosechas["trimestre"].astype(str)
    faltantes = base.assign(anio=base["fecha"].dt.year).groupby("anio")[
        [v for v in vars_m if spec["variables"][v]["tipo"] == "numerica"]].agg(lambda s: s.isna().mean())
    faltantes = faltantes.loc[2010:2015]

    # ------------------------------------------------------------------ 2. Réplica
    puntos = rp.puntuar_sql(base.drop(columns=["trimestre"]), spec)
    base = base.merge(puntos, on="id")
    comp = entregada.merge(base[["id", "pd", "puntaje"]], on="id", suffixes=("_dev", "_val"))
    tr_ids = set(entregada.loc[entregada["muestra"] == "entrenamiento", "id"])
    te_ids = set(entregada.loc[entregada["muestra"] == "prueba", "id"])
    tr, te = base[base["id"].isin(tr_ids)], base[base["id"].isin(te_ids)]

    # Re-estimación independiente: WoE y coeficientes con los cortes entregados
    woe_dif, X_tr = 0.0, pd.DataFrame(index=tr.index)
    for v in vars_m:
        s = spec["variables"][v]
        et = rp.etiquetar(tr, v, s)
        w = rp.woe_independiente(et, tr["malo"])
        woe_dif = max(woe_dif, float(np.max(np.abs(w - pd.Series(s["woe"]).reindex(w.index)))))
        X_tr[v] = et.map(w)
    b = rp.logistica_irls(X_tr.to_numpy(), tr["malo"].to_numpy())
    ee = rp.errores_estandar(X_tr.to_numpy(), b)
    coef = pd.DataFrame({"variable": ["intercepto", *vars_m],
                         "desarrollo": [spec["intercepto"], *[spec["coeficientes"][v] for v in vars_m]],
                         "replica": b, "error_estandar": ee})
    coef["diferencia"] = coef["replica"] - coef["desarrollo"]
    coef["z"] = coef["replica"] / coef["error_estandar"]
    coef["iv"] = [np.nan, *[spec["iv"][v] for v in vars_m]]
    replica = {
        "puntajes_identicos_pct": float((comp["puntaje_dev"] == comp["puntaje_val"]).mean()),
        "max_dif_puntaje": float((comp["puntaje_dev"] - comp["puntaje_val"]).abs().max()),
        "max_dif_woe": woe_dif, "max_dif_coeficiente": float(coef["diferencia"].abs().max()),
        "gini_reportado": {m: reporte[m]["gini"] for m in ("entrenamiento", "prueba")},
        "gini_replica": {"entrenamiento": pr.gini(tr["malo"], tr["pd"]), "prueba": pr.gini(te["malo"], te["pd"])},
        "ks_reportado": {m: reporte[m]["ks"] for m in ("entrenamiento", "prueba")},
        "ks_replica": {"entrenamiento": pr.ks(tr["malo"], tr["pd"]), "prueba": pr.ks(te["malo"], te["pd"])},
    }
    replica["dif_gini_max"] = max(abs(replica["gini_reportado"][m] - replica["gini_replica"][m]) for m in replica["gini_reportado"])
    res["replica"] = replica

    # ------------------------------------------------------------------ 3. Metodología
    woe_val = pd.DataFrame({v: rp.etiquetar(base, v, spec["variables"][v]).map(spec["variables"][v]["woe"]).fillna(0.0)
                            for v in vars_m})
    corr = woe_val.loc[tr.index].corr()
    np.fill_diagonal(corr.values, 0)
    signos_ok = bool((coef.loc[coef["variable"] != "intercepto", "replica"] < 0).all())
    monot = {}
    for v in vars_m:
        s = spec["variables"][v]
        if s["tipo"] == "numerica":
            w = [s["woe"][f"T{i}"] for i in range(len(s["cortes"]) + 1)]
            d = np.diff(w)
            monot[v] = bool(np.all(d >= 0) or np.all(d <= 0))
    # Retador: gradient boosting sobre variables originales (mismo entrenamiento)
    crudas = ["ingreso_anual", "dti", "uso_revolvente", "cuota_ingreso", "antiguedad_crediticia_anios",
              "cuentas_abiertas", "cuentas_totales", "hipotecas", "monto"]
    cat = ["grado", "antiguedad_laboral", "vivienda", "proposito", "verificacion_ingreso"]
    Xc = pd.concat([base[crudas], base[cat].astype("category")], axis=1)
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                         categorical_features="from_dtype", random_state=0)
    hgb.fit(Xc.loc[tr.index], tr["malo"])
    base["pd_retador"] = hgb.predict_proba(Xc)[:, 1]
    # Sensibilidad: el mismo scorecard sin el grado de Lending Club
    sin_grado = [v for v in vars_m if v != "grado"]
    b2 = rp.logistica_irls(X_tr[sin_grado].to_numpy(), tr["malo"].to_numpy())
    base["pd_sin_grado"] = 1 / (1 + np.exp(-(b2[0] + woe_val[sin_grado].to_numpy() @ b2[1:])))
    res["metodologia"] = {"signos_coherentes": signos_ok, "woe_monotono": monot,
                          "correlacion_max": float(corr.abs().max().max()),
                          "par_correlacion_max": list(corr.abs().stack().idxmax()),
                          "p_valor_max": float(2 * (1 - __import__("scipy").stats.norm.cdf(coef["z"].abs().iloc[1:].min())))}

    # ------------------------------------------------------------------ 4. Discriminación
    muestras = {"Prueba (desarrollo)": base[base["id"].isin(te_ids)]}
    for k, (a, z) in OOT.items():
        muestras[k] = base[(base["fecha"] >= a) & (base["fecha"] <= z)]
    gini_dev = pr.gini(te["malo"], te["pd"])
    filas = []
    for k, x in muestras.items():
        g = pr.gini(x["malo"], x["pd"])
        lo, hi = pr.gini_ic(x["malo"], x["pd"])
        caida = (gini_dev - g) / gini_dev
        filas.append({"muestra": k, "n": len(x), "tasa_malos": x["malo"].mean(), "pd_media": x["pd"].mean(),
                      "gini": g, "gini_ic_inf": lo, "gini_ic_sup": hi, "ks": pr.ks(x["malo"], x["pd"]),
                      "caida_relativa_gini": caida, "semaforo_gini": pr.semaforo(caida, pr.UMBRAL_CAIDA_GINI),
                      "gini_retador": pr.gini(x["malo"], x["pd_retador"]),
                      "gini_sin_grado": pr.gini(x["malo"], x["pd_sin_grado"])})
    discr = pd.DataFrame(filas)
    trimestral = []
    for q, x in base[(base["fecha"] >= "2010-01-01") & (base["fecha"] <= "2015-12-31")].groupby("trimestre"):
        x = x if str(q) > "2012Q4" else x[x["id"].isin(te_ids)]
        lo, hi = pr.gini_ic(x["malo"], x["pd"], B=200)
        trimestral.append({"trimestre": str(q), "n": len(x), "gini": pr.gini(x["malo"], x["pd"]), "ic_inf": lo, "ic_sup": hi,
                           "tasa_malos": x["malo"].mean(), "pd_media": x["pd"].mean()})
    trimestral = pd.DataFrame(trimestral)

    # ------------------------------------------------------------------ 5. Calibración (backtesting)
    cortes_rango = np.quantile(tr["puntaje"], np.linspace(0, 1, 9)[1:-1]).round(0)
    nombres = [f"R{i}" for i in range(1, 9)]  # R1 = más riesgo
    base["rango"] = pd.cut(base["puntaje"], [-np.inf, *cortes_rango, np.inf], labels=nombres)
    for k in muestras:
        muestras[k] = base.loc[muestras[k].index.intersection(base.index)] if False else base[base["id"].isin(muestras[k]["id"])]
    bt = pd.concat([pr.backtesting(x, "rango").assign(muestra=k) for k, x in muestras.items()])
    hl = pd.DataFrame([{"muestra": k, "estadistico_hl": pr.hosmer_lemeshow(x["malo"], x["pd"])[0],
                        "p_valor_hl": pr.hosmer_lemeshow(x["malo"], x["pd"])[1]} for k, x in muestras.items()])
    seg = pd.concat([pr.backtesting(muestras["Fuera de tiempo 2013"], s).rename(columns={s: "grupo"}).assign(segmento=s)
                     for s in ["proposito", "vivienda", "grado", "verificacion_ingreso"]])
    seg = seg[seg["n"] >= 300]

    # ------------------------------------------------------------------ 6. Estabilidad
    filas_psi = []
    for k in OOT:
        x = muestras[k]
        v_psi, t_psi = pr.psi(tr["puntaje"], x["puntaje"])
        fila = {"muestra": k, "psi_puntaje": v_psi, "semaforo": pr.semaforo(v_psi, pr.UMBRAL_PSI)}
        for v in vars_m:
            fila[f"csi_{v}"] = pr.psi_categorias(rp.etiquetar(tr, v, spec["variables"][v]),
                                                 rp.etiquetar(x, v, spec["variables"][v]))[0]
        filas_psi.append(fila)
    estab = pd.DataFrame(filas_psi)
    csi_largo = estab.melt(id_vars=["muestra"], value_vars=[c for c in estab if c.startswith("csi_")],
                           var_name="variable", value_name="csi")
    csi_largo["variable"] = csi_largo["variable"].str.replace("csi_", "")
    csi_largo["semaforo"] = csi_largo["csi"].map(lambda v: pr.semaforo(v, pr.UMBRAL_PSI))
    hip_tr = rp.etiquetar(tr, "hipotecas", spec["variables"]["hipotecas"]).value_counts(normalize=True)

    res["discriminacion"] = discr.to_dict(orient="records")
    res["hosmer_lemeshow"] = hl.to_dict(orient="records")
    res["estabilidad"] = estab.to_dict(orient="records")
    res["hipotecas_sin_dato_desarrollo"] = float(hip_tr.get("Sin dato", 0))
    res["cortes_rango"] = cortes_rango.tolist()

    # ------------------------------------------------------------------ 7. Recomendaciones
    d14 = discr.set_index("muestra").loc["Fuera de tiempo 2014"]
    d13 = discr.set_index("muestra").loc["Fuera de tiempo 2013"]
    csi_hip = float(estab["csi_hipotecas"].max())
    z_viv = float(coef.loc[coef["variable"] == "vivienda", "z"].iloc[0])
    reco = pd.DataFrame([
        {"id": "R-01", "area": "Desempeño (calibración)", "criticidad": "Alta",
         "hallazgo": f"En 2014 la PD media fue {d14['pd_media']:.1%} y el default observado {d14['tasa_malos']:.1%}; "
                     f"los 8 rangos subestiman (prueba binomial, p < 0.05) y Hosmer-Lemeshow rechaza.",
         "recomendacion": "Recalibrar la PD con cosechas recientes y confirmar con la cartera completa si el alza es real.",
         "responsable": "Científico de datos dueño del modelo", "plazo_dias": 30},
        {"id": "R-02", "area": "Datos", "criticidad": "Alta",
         "hallazgo": "La base solo trae créditos terminados (pagados o castigados); faltan los vigentes, por lo que la tasa "
                     "de default de las cosechas recientes puede estar inflada.",
         "recomendacion": "Pedir la cartera completa con créditos vigentes y una fecha de corte para medir default a 12 meses.",
         "responsable": "Product owner y equipo de datos", "plazo_dias": 30},
        {"id": "R-03", "area": "Datos y metodología", "criticidad": "Alta",
         "hallazgo": f"La variable hipotecas falta en el 100% de 2010-2011 y en el {faltantes.loc[2012, 'hipotecas']:.0%} de 2012 "
                     f"({res['hipotecas_sin_dato_desarrollo']:.0%} del entrenamiento); desde 2013 nunca falta. "
                     f"Su tramo 'Sin dato' mide la fecha de desembolso, no el riesgo, y su CSI es {csi_hip:.2f}.",
         "recomendacion": "Reestimar sin ese tramo, usando solo cosechas con el dato, o retirar la variable.",
         "responsable": "Científico de datos dueño del modelo", "plazo_dias": 60},
        {"id": "R-04", "area": "Metodología", "criticidad": "Media",
         "hallazgo": f"El modelo depende del grado que asigna Lending Club: sin él, el Gini de 2013 baja de {d13['gini']:.2f} a "
                     f"{d13['gini_sin_grado']:.2f}. Un cambio en esa calificación externa cambia el modelo.",
         "recomendacion": "Documentar la dependencia, vigilar la distribución del grado y tener un plan si cambia su política.",
         "responsable": "Product owner del modelo", "plazo_dias": 60},
        {"id": "R-05", "area": "Metodología", "criticidad": "Baja",
         "hallazgo": f"La variable vivienda no es significativa (z = {z_viv:.2f}) y aporta poco (IV {spec['iv']['vivienda']:.3f}).",
         "recomendacion": "Evaluar retirarla en la próxima versión para simplificar el modelo.",
         "responsable": "Científico de datos dueño del modelo", "plazo_dias": 90},
        {"id": "R-06", "area": "Seguimiento", "criticidad": "Media",
         "hallazgo": "El propósito del crédito cambió de mezcla (CSI {:.2f} en 2013) y dos propósitos se subestiman en 2013 "
                     "(mejoras del hogar y compras grandes).".format(float(estab['csi_proposito'].iloc[0])),
         "recomendacion": "Sumar al informe de seguimiento la calibración por propósito y por grado, con umbrales y alertas.",
         "responsable": "Equipo de seguimiento", "plazo_dias": 90},
    ])
    reco["estado"] = "Abierta"
    reco["evidencia"] = ["tablas/backtesting_rangos.csv", "tablas/cosechas_trimestrales.csv", "tablas/faltantes_por_anio.csv",
                         "tablas/discriminacion.csv", "tablas/replica_coeficientes.csv", "tablas/backtesting_segmentos_2013.csv"]
    res["recomendaciones"] = reco.to_dict(orient="records")

    # Guardar
    reco.to_csv(T / "registro_recomendaciones.csv", index=False)
    cosechas.to_csv(T / "cosechas_trimestrales.csv", index=False)
    faltantes.round(4).to_csv(T / "faltantes_por_anio.csv")
    coef.to_csv(T / "replica_coeficientes.csv", index=False)
    discr.to_csv(T / "discriminacion.csv", index=False)
    trimestral.to_csv(T / "gini_trimestral.csv", index=False)
    bt.to_csv(T / "backtesting_rangos.csv", index=False)
    hl.to_csv(T / "hosmer_lemeshow.csv", index=False)
    seg.to_csv(T / "backtesting_segmentos_2013.csv", index=False)
    estab.to_csv(T / "estabilidad_psi_csi.csv", index=False)
    csi_largo.to_csv(T / "csi_por_variable.csv", index=False)
    (T / "puntaje.sql").write_text(rp.sql_puntaje(spec, tabla="solicitudes") + ";\n")
    json.dump(res, open(T / "resultados.json", "w"), indent=2, ensure_ascii=False, default=float)
    if figuras:
        graficar(cosechas, trimestral, bt, csi_largo, gini_dev)
    return {"res": res, "coef": coef, "discr": discr, "trimestral": trimestral, "bt": bt, "hl": hl, "seg": seg,
            "estab": estab, "csi": csi_largo, "reco": reco, "faltantes": faltantes, "cosechas": cosechas}


def graficar(cosechas, trimestral, bt, csi, gini_dev):
    c = cosechas[(cosechas["trimestre"] >= "2010Q1") & (cosechas["trimestre"] <= "2016Q4")]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(c["trimestre"], c["tasa_malos"] * 100, color=AZUL, lw=2, marker="o", ms=3.5)
    ax.axvspan("2010Q1", "2012Q4", color=AZUL, alpha=0.07, lw=0)
    ax.axvspan("2013Q1", "2014Q4", color=NARANJA, alpha=0.07, lw=0)
    ax.text(5.5, 2, "Desarrollo", ha="center", color=TEXTO2, fontsize=9)
    ax.text(15.5, 2, "Fuera de tiempo", ha="center", color=TEXTO2, fontsize=9)
    ax.set_ylabel("% de créditos en default")
    ax.set_title("Tasa de default por trimestre de desembolso (créditos a 36 meses)")
    ax.set_xticks(range(0, len(c), 2))
    ax.set_xticklabels(c["trimestre"].iloc[::2], rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 26)
    ax.annotate("Las cosechas recientes caen porque\nla base no trae los créditos vigentes", xy=(25, 3), xytext=(17.2, 5.5),
                fontsize=8.5, color=TEXTO2, arrowprops=dict(arrowstyle="->", color=GRIS))
    fig.tight_layout(); fig.savefig(F / "tasa_default_trimestral.png"); plt.close(fig)

    t = trimestral
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.fill_between(range(len(t)), t["ic_inf"], t["ic_sup"], color=AZUL, alpha=0.15, lw=0)
    ax.plot(range(len(t)), t["gini"], color=AZUL, lw=2, marker="o", ms=3.5, label="Gini del trimestre (IC 95%)")
    ax.axhline(gini_dev, color=GRIS, lw=1.5, ls="--", label=f"Gini en la prueba de desarrollo ({gini_dev:.2f})")
    ax.axhline(gini_dev * 0.8, color=ROJO, lw=1, ls=":", label="Caída de 20% (umbral rojo)")
    ax.set_xticks(range(0, len(t), 2))
    ax.set_xticklabels(t["trimestre"].iloc[::2], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Gini")
    ax.set_title("Poder de discriminación por trimestre")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_ylim(0, 0.6)
    ax.text(5.5, 0.56, "2010-2012: solo la muestra de prueba", ha="center", fontsize=8.5, color=TEXTO2)
    fig.tight_layout(); fig.savefig(F / "gini_trimestral.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (m, g) in zip(axes, bt.groupby("muestra", sort=False)):
        x = np.arange(len(g))
        ax.bar(x, g["tasa_observada"] * 100, color=GRIS, width=0.6, label="Tasa observada")
        ax.errorbar(x, g["tasa_observada"] * 100, yerr=[(g["tasa_observada"] - g["ic_inf"]) * 100, (g["ic_sup"] - g["tasa_observada"]) * 100],
                    fmt="none", ecolor=TEXTO2, lw=1, capsize=2)
        ax.plot(x, g["pd_esperada"] * 100, color=AZUL, lw=2, marker="o", ms=4, label="PD esperada")
        malos = g["resultado"] == "Subestima"
        ax.scatter(x[malos], g.loc[malos, "tasa_observada"] * 100 + 2.2, marker="v", color=ROJO, s=22, label="Subestima (p < 0.05)")
        ax.set_xticks(x)
        ax.set_xticklabels(g["rango"], fontsize=8)
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("Rango de puntaje (R1 = más riesgo)")
    axes[0].set_ylabel("% de default")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(F / "backtesting_rangos.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    p = csi.pivot(index="variable", columns="muestra", values="csi").sort_values("Fuera de tiempo 2014")
    y = np.arange(len(p))
    tope = 0.45
    ax.barh(y + 0.2, p["Fuera de tiempo 2013"].clip(upper=tope), height=0.38, color=AZUL, label="2013")
    ax.barh(y - 0.2, p["Fuera de tiempo 2014"].clip(upper=tope), height=0.38, color=NARANJA, label="2014")
    for i, (a, b_) in enumerate(zip(p["Fuera de tiempo 2013"], p["Fuera de tiempo 2014"])):
        if max(a, b_) > tope:
            ax.text(tope - 0.005, i, f"{max(a, b_):.1f} (fuera de escala)", va="center", ha="right", fontsize=8.5, color="white")
    ax.set_xlim(0, tope)
    ax.axvline(0.10, color=GRIS, ls="--", lw=1)
    ax.axvline(0.25, color=ROJO, ls=":", lw=1)
    ax.text(0.103, len(p) - 0.4, "0.10", color=TEXTO2, fontsize=8)
    ax.text(0.253, len(p) - 0.4, "0.25", color=ROJO, fontsize=8)
    nombres_v = {"hipotecas": "Hipotecas", "proposito": "Propósito", "grado": "Grado", "dti": "Deuda sobre ingreso (DTI)",
                 "uso_revolvente": "Uso de línea revolvente", "ingreso_anual": "Ingreso anual", "vivienda": "Vivienda",
                 "cuota_ingreso": "Cuota sobre ingreso"}
    ax.set_yticks(y)
    ax.set_yticklabels([nombres_v.get(v, v) for v in p.index])
    ax.set_xlabel("CSI frente a la muestra de desarrollo")
    ax.set_title("Estabilidad de cada variable del modelo")
    ax.legend(frameon=False, loc="center right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(F / "estabilidad_csi.png"); plt.close(fig)


if __name__ == "__main__":
    o = correr()
    r = o["res"]
    print(json.dumps({k: r[k] for k in ("datos", "replica", "metodologia")}, indent=1, default=float, ensure_ascii=False))
    pd.set_option("display.width", 220)
    print(o["coef"].round(4).to_string())
    print(o["discr"].round(3).to_string())
    print(o["trimestral"].round(3).to_string())
    print(o["bt"].round(3).to_string())
    print(o["hl"].round(4).to_string())
    print(o["seg"].round(3).to_string())
    print(o["estab"].round(3).to_string())
    print(o["faltantes"].round(3).to_string())
    print(r["hipotecas_sin_dato_desarrollo"])
    print(o["reco"][["id", "criticidad", "hallazgo"]].to_string())
