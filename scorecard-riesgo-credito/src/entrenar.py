"""Construye el scorecard de punta a punta y guarda tablas, figuras, el SQL de puntaje y
las métricas. Uso:

    python src/entrenar.py            # usa data/raw/cs-training.csv y cs-test.csv

Todo es reproducible (semilla 42).
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecard as sc  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 42
GANANCIA_BUENO, PERDIDA_MALO = 1.0, 8.0  # supuesto de negocio (se prueba su sensibilidad)

AZUL, NARANJA, GRIS, TEXTO, TEXTO2 = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 10, "axes.edgecolor": GRIS,
    "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": TEXTO, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def datos_sin_codigos(df: pd.DataFrame) -> pd.DataFrame:
    """Entrada del modelo de comparación (gradient boosting) sin binning."""
    x = df[sc.VARIABLES].copy()
    for c in sc.ATRASOS:
        x[c] = x[c].replace({96: np.nan, 98: np.nan})
    return x


def escenario_captacion(df: pd.DataFrame, n: int = 20_000, semilla: int = SEMILLA) -> pd.DataFrame:
    """Escenario de monitoreo: una campaña de captación que atrae el triple de jóvenes
    (menos de 35 años) y el doble de clientes con sus líneas casi copadas. Son clientes
    reales del conjunto de prueba, remuestreados con esos pesos."""
    w = np.where(df["edad"] < 35, 3.0, 1.0) * np.where(df["uso_lineas_revolventes"] > 0.7, 2.0, 1.0)
    return df.sample(n=n, replace=True, weights=w, random_state=semilla)


def correr(ruta_train=RAIZ / "data/raw/cs-training.csv", ruta_nuevo=RAIZ / "data/raw/cs-test.csv",
           salida=RAIZ, figuras=True) -> dict:
    salida = Path(salida)
    (salida / "tablas").mkdir(parents=True, exist_ok=True)
    (salida / "sql").mkdir(parents=True, exist_ok=True)
    (salida / "reports/figuras").mkdir(parents=True, exist_ok=True)
    escala = sc.Escala()

    # 1. Datos y partición (el 30% de prueba no se usa hasta evaluar)
    df = sc.cargar(ruta_train)
    tr, te = train_test_split(df, test_size=0.3, stratify=df[sc.OBJETIVO], random_state=SEMILLA)

    # 2. Binning monótono y valor de información, solo con entrenamiento
    bins = sc.ajustar_binnings(tr)
    iv = sc.tabla_iv(bins)
    woe_tr = sc.transformar_woe(tr, bins, sc.VARIABLES)

    # 3. Selección y regresión logística
    candidatas, excl_iv = sc.seleccionar_variables(woe_tr, iv)
    lr, variables, excl_modelo = sc.ajustar_logistica(woe_tr, tr[sc.OBJETIVO], candidatas)
    excluidas = pd.concat([excl_iv, excl_modelo], ignore_index=True)
    pvalores = sc.valores_p(lr, woe_tr[variables])

    # 4. Tabla de puntaje y puntaje de cada cliente
    tabla = sc.tabla_puntaje(lr, variables, bins, escala)
    s_tr, s_te = sc.puntuar(tr, tabla, bins), sc.puntuar(te, tabla, bins)

    # 5. Métricas y comparación con un modelo de caja negra
    m_tr, m_te = sc.metricas(tr[sc.OBJETIVO], -s_tr), sc.metricas(te[sc.OBJETIVO], -s_te)
    ic = sc.gini_bootstrap(te[sc.OBJETIVO], -s_te)
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEMILLA)
    hgb.fit(datos_sin_codigos(tr), tr[sc.OBJETIVO])
    m_hgb = sc.metricas(te[sc.OBJETIVO], hgb.predict_proba(datos_sin_codigos(te))[:, 1])
    bandas = sc.bandas_puntaje(s_te, te[sc.OBJETIVO], escala)

    # 6. Puntos de corte
    cortes = sc.tabla_cortes(s_te, te[sc.OBJETIVO], cortes=range(450, 631, 5),
                             ganancia_bueno=GANANCIA_BUENO, perdida_malo=PERDIDA_MALO)
    corte = int(cortes.loc[cortes["ganancia_por_mil"].idxmax(), "corte"])
    sensibilidad = []
    for perdida in (5.0, 8.0, 12.0):
        t = sc.tabla_cortes(s_te, te[sc.OBJETIVO], cortes=range(500, 611, 5), perdida_malo=perdida)
        f = t.loc[t["ganancia_por_mil"].idxmax()]
        sensibilidad.append({"perdida_por_malo": perdida, "corte_optimo": int(f["corte"]),
                             "aprobacion": f["aprobacion"], "mora_aprobados": f["mora_aprobados"]})
    sensibilidad = pd.DataFrame(sensibilidad)

    pd_eq = GANANCIA_BUENO / (GANANCIA_BUENO + PERDIDA_MALO)
    segmentos = {
        "Edad": lambda d: pd.cut(d["edad"], [0, 34, 59, 200], labels=["Menos de 35", "35 a 59", "60 o más"]).astype(str),
        "Ingreso": lambda d: pd.Series(np.where(d["ingreso_mensual"].isna(), "Sin ingreso declarado",
                                                "Con ingreso declarado"), index=d.index),
    }
    filas_seg = []
    for nombre, f in segmentos.items():
        cal = sc.corte_por_segmento(s_tr, tr[sc.OBJETIVO], f(tr), pd_eq, escala)
        seg_te = f(te)
        for _, r in cal.iterrows():
            m = seg_te == r["segmento"]
            ap = s_te[m] >= corte
            filas_seg.append({"tipo": nombre, "segmento": r["segmento"], "clientes_prueba": int(m.sum()),
                              "mora_segmento": te.loc[m, sc.OBJETIVO].mean(), "aprobacion": ap.mean(),
                              "mora_aprobados": te.loc[m, sc.OBJETIVO][ap].mean(),
                              "corte_propio": r["corte_segmento"], "diferencia_puntos": r["diferencia_puntos"]})
    cortes_seg = pd.DataFrame(filas_seg)

    # 7. Monitoreo: PSI del puntaje y de cada variable
    nuevo = sc.cargar(ruta_nuevo)
    s_nuevo = sc.puntuar(nuevo, tabla, bins)
    esc = escenario_captacion(te)
    s_esc = sc.puntuar(esc, tabla, bins)
    psi_filas = []
    for nombre, base_nueva, s_n, nota in [
        ("Prueba (30% separado)", te, s_te, "Misma población que el desarrollo"),
        ("Solicitudes nuevas (cs-test, sin etiqueta)", nuevo, s_nuevo, "101,503 solicitudes del mismo concurso"),
        ("Escenario: campaña de captación", esc, s_esc, "Triple de jóvenes y doble de líneas casi copadas"),
    ]:
        v_psi, _ = sc.psi(s_tr, s_n)
        csi = sc.psi_por_variable(tr, base_nueva, bins, variables)
        psi_filas.append({"poblacion": nombre, "nota": nota, "clientes": len(base_nueva), "psi_puntaje": v_psi,
                          "semaforo": sc.semaforo([v_psi])[0], "variable_mas_movida": csi.iloc[0]["variable"],
                          "psi_variable_mas_movida": csi.iloc[0]["psi"],
                          "aprobacion_con_corte": float((s_n >= corte).mean())})
    psi_tabla = pd.DataFrame(psi_filas)
    csi_escenario = sc.psi_por_variable(tr, esc, bins, variables)
    m_esc = sc.metricas(esc[sc.OBJETIVO], -s_esc)
    mora_esc = {"mora_real": float(esc[sc.OBJETIVO].mean()),
                "mora_que_espera_el_puntaje": float(escala.pd_desde_puntaje(s_esc).mean()),
                "gini": m_esc["gini"], "aprobacion": float((s_esc >= corte).mean()),
                "mora_aprobados": float(esc.loc[s_esc >= corte, sc.OBJETIVO].mean())}

    # 8. Exportar: SQL del puntaje y comprobación de que da lo mismo que Python
    sql = sc.a_sql(tabla, bins)
    (salida / "sql/puntaje.sql").write_text(sql, encoding="utf-8")
    original = pd.read_csv(ruta_train, index_col=0).rename(columns=sc.RENOMBRAR).loc[te.index[:5000]]
    original.index.name = "id"
    con = sqlite3.connect(":memory:")
    original.reset_index().to_sql("solicitudes", con, index=False)
    s_sql = pd.read_sql(sql, con).set_index("id")["puntaje"]
    sql_coincide = bool((s_sql.reindex(original.index) == s_te.loc[original.index]).all())

    # 9. Guardar tablas
    t = salida / "tablas"
    iv.assign(seleccionada=iv["variable"].isin(variables)).to_csv(t / "valor_informacion.csv", index=False)
    pd.concat([b.tabla for b in bins.values()]).to_csv(t / "tramos_woe.csv", index=False)
    excluidas.to_csv(t / "variables_excluidas.csv", index=False)
    coef = pd.DataFrame({"variable": variables, "coeficiente": lr.coef_[0], "valor_p": pvalores.drop("intercepto").values})
    coef.to_csv(t / "coeficientes.csv", index=False)
    tabla.to_csv(t / "tabla_puntaje.csv", index=False)
    bandas.to_csv(t / "bandas_puntaje.csv", index=False)
    cortes.to_csv(t / "puntos_de_corte.csv", index=False)
    sensibilidad.to_csv(t / "sensibilidad_corte.csv", index=False)
    cortes_seg.to_csv(t / "cortes_por_segmento.csv", index=False)
    psi_tabla.to_csv(t / "monitoreo_psi.csv", index=False)
    csi_escenario.to_csv(t / "monitoreo_psi_variables_escenario.csv", index=False)
    json.dump({v: {"cortes": bins[v].cortes, "especiales": list(bins[v].especiales)} for v in variables},
              open(t / "tramos_scorecard.json", "w"), indent=2)

    fila_corte = cortes.set_index("corte").loc[corte]
    resultados = {
        "clientes": len(df), "mora_total": float(df[sc.OBJETIVO].mean()),
        "variables_scorecard": variables, "n_variables_candidatas": len(sc.VARIABLES),
        "entrenamiento": m_tr, "prueba": m_te, "gini_ic95_prueba": ic, "gradient_boosting_prueba": m_hgb,
        "escala": {"puntos_base": escala.puntos_base, "odds_base": escala.odds_base, "pdo": escala.pdo},
        "puntaje_min": int(tabla.groupby("variable")["puntos"].min().sum()),
        "puntaje_max": int(tabla.groupby("variable")["puntos"].max().sum()),
        "corte": corte, "aprobacion_corte": float(fila_corte["aprobacion"]),
        "mora_aprobados_corte": float(fila_corte["mora_aprobados"]),
        "malos_evitados_corte": float(fila_corte["malos_evitados"]),
        "buenos_rechazados_corte": float(fila_corte["buenos_rechazados"]),
        "ganancia_por_mil_corte": float(fila_corte["ganancia_por_mil"]),
        "ganancia_por_mil_aprobar_todos": float(cortes.iloc[0]["ganancia_por_mil"]) if cortes.iloc[0]["aprobacion"] == 1 else
        float((1 - te[sc.OBJETIVO].mean()) * GANANCIA_BUENO * 1000 - te[sc.OBJETIVO].mean() * PERDIDA_MALO * 1000),
        "diferencia_max_corte_segmento": float(cortes_seg["diferencia_puntos"].abs().max()),
        "escenario_captacion": mora_esc, "sql_coincide_con_python": sql_coincide,
    }
    json.dump(resultados, open(t / "resultados.json", "w"), indent=2, ensure_ascii=False, default=float)

    if figuras:
        graficar(salida / "reports/figuras", iv, variables, bins, s_te, te, escala, cortes, corte, bandas,
                 s_tr, s_esc, csi_escenario)
    return {"resultados": resultados, "tabla": tabla, "bins": bins, "variables": variables, "lr": lr,
            "iv": iv, "excluidas": excluidas, "bandas": bandas, "cortes": cortes, "sensibilidad": sensibilidad,
            "cortes_seg": cortes_seg, "psi": psi_tabla, "csi_escenario": csi_escenario, "coef": coef,
            "train": tr, "test": te, "s_tr": s_tr, "s_te": s_te, "s_esc": s_esc, "escenario": esc}


def graficar(dirf: Path, iv, variables, bins, s_te, te, escala, cortes, corte, bandas, s_tr, s_esc, csi_esc):
    # Valor de información
    fig, ax = plt.subplots(figsize=(7, 3.8))
    t = iv.iloc[::-1]
    colores = [AZUL if v in variables else GRIS for v in t["variable"]]
    ax.barh([sc.ETIQUETAS[v] for v in t["variable"]], t["iv"], color=colores, height=0.6)
    for y_, v in enumerate(t["iv"]):
        ax.text(v + 0.01, y_, f"{v:.2f}", va="center", fontsize=8.5, color=TEXTO2)
    ax.axvline(0.02, color=TEXTO2, lw=0.8, ls=":")
    ax.set_xlabel("Valor de información (IV)")
    ax.set_title("Qué tanto separa cada variable a buenos de malos")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=AZUL, label="En el scorecard"), Patch(color=GRIS, label="Excluida")],
              frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(dirf / "valor_informacion.png"); plt.close(fig)

    # Tasa de malos por tramo (small multiples)
    n = len(variables)
    cols = 4
    filas = int(np.ceil(n / cols))
    fig, axes = plt.subplots(filas, cols, figsize=(12, 3 * filas))
    for ax, v in zip(axes.flat, variables):
        tb = bins[v].tabla
        ax.bar(range(len(tb)), tb["tasa_malos"] * 100, color=AZUL, width=0.6)
        ax.set_xticks(range(len(tb)), tb["tramo"], rotation=40, ha="right", fontsize=7.5)
        ax.set_title(sc.ETIQUETAS[v], fontsize=9.5)
        ax.set_ylabel("% de malos", fontsize=8)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Tasa de malos por tramo: todos los tramos van en un solo sentido", fontweight="bold", color=TEXTO)
    fig.tight_layout(); fig.savefig(dirf / "tasa_malos_por_tramo.png"); plt.close(fig)

    # Distribución del puntaje, buenos vs malos
    fig, ax = plt.subplots(figsize=(7, 3.6))
    rango = np.arange(s_te.min() // 5 * 5, s_te.max() + 10, 5)
    for etiqueta, mask, color in [("Buenos", te[sc.OBJETIVO] == 0, AZUL), ("Malos", te[sc.OBJETIVO] == 1, NARANJA)]:
        ax.hist(s_te[mask], bins=rango, density=True, histtype="step", lw=2, color=color, label=etiqueta)
    ax.axvline(corte, color=TEXTO2, lw=1, ls="--")
    ax.text(corte + 2, ax.get_ylim()[1] * 0.9, f"Corte {corte}", color=TEXTO2, fontsize=8.5)
    ax.set_xlabel("Puntaje"); ax.set_ylabel("Densidad")
    ax.set_title("El puntaje separa a buenos y malos (prueba)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(dirf / "distribucion_puntaje.png"); plt.close(fig)

    # Curva aprobación vs mora de aprobados
    fig, ax = plt.subplots(figsize=(7, 3.8))
    c = cortes.dropna()
    ax.plot(c["aprobacion"] * 100, c["mora_aprobados"] * 100, color=AZUL, lw=2, marker="o", ms=4)
    for _, r in c.iterrows():
        if (r["corte"] % 20 == 0 and r["corte"] >= 500 and abs(r["corte"] - corte) > 10) or r["corte"] == corte:
            ax.annotate(int(r["corte"]), (r["aprobacion"] * 100, r["mora_aprobados"] * 100),
                        textcoords="offset points", xytext=(4, -10), fontsize=7.5, color=TEXTO2)
    f = c.set_index("corte").loc[corte]
    ax.scatter([f["aprobacion"] * 100], [f["mora_aprobados"] * 100], s=80, color=NARANJA, zorder=3,
               edgecolor="white", linewidth=2, label=f"Corte elegido ({corte})")
    ax.axhline(te[sc.OBJETIVO].mean() * 100, color=GRIS, ls=":", lw=1)
    ax.text(2, te[sc.OBJETIVO].mean() * 100 - 0.35, "Mora si se aprueba a todos", fontsize=8, color=TEXTO2)
    ax.set_xlabel("% de solicitudes aprobadas"); ax.set_ylabel("% de mora en los aprobados")
    ax.set_title("Cuánta mora se acepta a cambio de aprobar más")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.85))
    fig.tight_layout(); fig.savefig(dirf / "aprobacion_vs_mora.png"); plt.close(fig)

    # Calibración por decil
    fig, ax = plt.subplots(figsize=(5.2, 4))
    mx = max(bandas["tasa_malos"].max(), bandas["pd_esperada"].max()) * 100 * 1.08
    ax.plot([0, mx], [0, mx], color=GRIS, lw=1, ls=":")
    ax.plot(bandas["pd_esperada"] * 100, bandas["tasa_malos"] * 100, color=AZUL, lw=2, marker="o", ms=5)
    ax.set_xlabel("Mora que promete el puntaje (%)"); ax.set_ylabel("Mora observada (%)")
    ax.set_title("Calibración por decil de puntaje (prueba)")
    fig.tight_layout(); fig.savefig(dirf / "calibracion.png"); plt.close(fig)

    # Monitoreo: distribución del puntaje en el escenario y PSI por variable
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    rango = np.arange(s_tr.min() // 5 * 5, s_tr.max() + 10, 5)
    ax.hist(s_tr, bins=rango, density=True, histtype="step", lw=2, color=AZUL, label="Desarrollo")
    ax.hist(s_esc, bins=rango, density=True, histtype="step", lw=2, color=NARANJA, label="Escenario de captación")
    ax.set_xlabel("Puntaje"); ax.set_ylabel("Densidad"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("El puntaje se corre a la izquierda")
    ax = axes[1]
    t = csi_esc.iloc[::-1]
    color_sem = {"Estable": GRIS, "Vigilar": "#f2a600", "Alerta": NARANJA}
    ax.barh([sc.ETIQUETAS[v] for v in t["variable"]], t["psi"], color=[color_sem[s] for s in t["semaforo"]], height=0.6)
    for y_, (v, s) in enumerate(zip(t["psi"], t["semaforo"])):
        ax.text(v + 0.005, y_, f"{v:.3f} · {s}", va="center", fontsize=8, color=TEXTO2)
    for x_ in (0.10, 0.25):
        ax.axvline(x_, color=TEXTO2, lw=0.8, ls=":")
    ax.set_xlabel("PSI de la variable frente al desarrollo")
    ax.set_title("Qué variables se movieron")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(0.3, t["psi"].max() * 1.35))
    fig.tight_layout(); fig.savefig(dirf / "monitoreo_psi.png"); plt.close(fig)


if __name__ == "__main__":
    r = correr()["resultados"]
    print(json.dumps({k: r[k] for k in ["prueba", "gini_ic95_prueba", "gradient_boosting_prueba", "corte",
                                        "aprobacion_corte", "mora_aprobados_corte", "malos_evitados_corte",
                                        "sql_coincide_con_python", "escenario_captacion"]}, indent=2, default=float))
