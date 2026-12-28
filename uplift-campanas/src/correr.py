"""Corre el análisis completo y guarda tablas y figuras. Uso:

    python src/correr.py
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
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uplift as up  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 42
MARGEN, COSTO = 0.40, 0.05   # supuestos: margen bruto sobre el gasto y costo por correo (dólares)

AZUL, NARANJA, AQUA, GRIS, TEXTO, TEXTO2 = "#257de0", "#f47230", "#00b894", "#b4b4b4", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 10, "axes.edgecolor": GRIS,
    "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": TEXTO, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def puntajes(d, X, tr, te, campana):
    """Puntajes de los distintos enfoques para una campaña, calculados en prueba."""
    mtr = d.loc[tr, "brazo"].isin(["control", campana]).to_numpy()
    itr = tr[mtr]
    ttr = (d.loc[itr, "brazo"] == campana).to_numpy()
    y = d.loc[itr, "visita"].to_numpy()
    s = up.s_learner(X.loc[tr], d.loc[tr, "visita"].to_numpy(), d.loc[tr, "brazo"].to_numpy(), X.loc[te])
    return {
        "Uplift (un modelo, S-learner)": (s[campana] - s["control"]).to_numpy(),
        "Uplift (dos modelos, T-learner)": up.t_learner(X.loc[itr], y, ttr, X.loc[te]),
        "Uplift (dos logísticas)": up.t_learner(X.loc[itr], y, ttr, X.loc[te], modelo="logistica"),
        "Modelo de respuesta (habitual)": up.modelo_respuesta(X.loc[itr], y, ttr, X.loc[te]),
    }, s


def correr(salida=RAIZ, figuras=True) -> dict:
    salida = Path(salida)
    for c in ("tablas", "reports/figuras"):
        (salida / c).mkdir(parents=True, exist_ok=True)
    d, X = up.cargar(salida / "data/raw/hillstrom.csv")

    # 1. Validez del experimento e impacto promedio
    bal = up.balance(X, d["brazo"])
    ate = up.impacto_promedio(d)

    # 2. Calidad del ranking: coeficiente Qini en 5 particiones distintas
    filas_q = []
    for semilla in range(5):
        tr, te = train_test_split(d.index, test_size=0.4, stratify=d["brazo"], random_state=semilla)
        dt = d.loc[te]
        for campana in ("mujeres", "hombres"):
            ps, _ = puntajes(d, X, tr, te, campana)
            ps["Al azar"] = np.random.default_rng(semilla).random(len(te))
            m = dt["brazo"].isin(["control", campana]).to_numpy()
            for nombre, p in ps.items():
                filas_q.append({"semilla": semilla, "campana": campana, "enfoque": nombre,
                                "qini": up.coef_qini(p[m], dt["visita"].to_numpy()[m], dt["brazo"].to_numpy()[m] == campana)})
    qini = pd.DataFrame(filas_q).groupby(["campana", "enfoque"])["qini"].agg(["mean", "std"]).reset_index()

    # Partición principal
    tr, te = train_test_split(d.index, test_size=0.4, stratify=d["brazo"], random_state=SEMILLA)
    dt = d.loc[te]
    ps, s = puntajes(d, X, tr, te, "mujeres")
    up_m = ps["Uplift (un modelo, S-learner)"]
    resp_m = ps["Modelo de respuesta (habitual)"]
    m = dt["brazo"].isin(["control", "mujeres"]).to_numpy()
    tratado = dt["brazo"].to_numpy()[m] == "mujeres"
    deciles = up.uplift_por_decil(up_m[m], dt["visita"].to_numpy()[m], tratado)
    deciles_resp = up.uplift_por_decil(resp_m[m], dt["visita"].to_numpy()[m], tratado)
    curvas = {k: up.curva_qini(v[m], dt["visita"].to_numpy()[m], tratado) for k, v in
              [("Uplift", up_m), ("Modelo de respuesta", resp_m), ("Al azar", np.random.default_rng(1).random(len(te)))]}

    # 3. Presupuesto: a qué fracción de la base mandar el correo de mujer
    base = np.repeat("control", len(te))
    v0 = up.valor_politica(base, dt["brazo"], dt["visita"])
    v_todos = up.valor_politica(np.repeat("mujeres", len(te)), dt["brazo"], dt["visita"])
    filas_p = []
    azar = np.random.default_rng(3).random(len(te))
    for frac in np.arange(0.1, 1.01, 0.1):
        for nombre, p in [("Uplift", up_m), ("Modelo de respuesta", resp_m), ("Al azar", azar)]:
            pol = np.where(up.top_k(p, frac), "mujeres", "control")
            v = up.valor_politica(pol, dt["brazo"], dt["visita"])
            g = up.valor_politica(pol, dt["brazo"], dt["gasto"])
            filas_p.append({"fraccion_contactada": round(frac, 1), "enfoque": nombre,
                            "visitas_extra_por_mil": (v - v0) * 1000,
                            "pct_del_efecto_total": (v - v0) / (v_todos - v0), "gasto_por_cliente": g})
    presupuesto = pd.DataFrame(filas_p)

    # 4. Quiénes son los persuadibles
    q = pd.qcut(pd.Series(up_m, index=te).rank(method="first", ascending=False), 5, labels=[f"Q{i}" for i in range(1, 6)])
    perfil = dt.assign(quintil=q.values).groupby("quintil", observed=True).agg(
        uplift_predicho=("visita", lambda s: np.nan), compro_mujer=("compro_mujer", "mean"),
        compro_hombre=("compro_hombre", "mean"), cliente_nuevo=("cliente_nuevo", "mean"),
        meses_desde_ultima_compra=("meses_desde_ultima_compra", "mean"), gasto_ultimo_anio=("gasto_ultimo_anio", "mean"))
    perfil["uplift_predicho"] = pd.Series(up_m, index=te).groupby(q.values, observed=True).mean().values
    reales = []
    for qq in perfil.index:
        mm = (q.values == qq) & dt["brazo"].isin(["control", "mujeres"]).to_numpy()
        sub = dt[mm]
        reales.append(sub.loc[sub["brazo"] == "mujeres", "visita"].mean() - sub.loc[sub["brazo"] == "control", "visita"].mean())
    perfil["uplift_real"] = reales
    perfil = perfil.reset_index()

    # 5. Dinero: valor de cada política en prueba (margen 40%, costo 0.05 por correo)
    tasa_compra = {b: d.loc[tr][d.loc[tr, "brazo"] == b]["compra"].sum() / d.loc[tr][d.loc[tr, "brazo"] == b]["visita"].sum() for b in up.BRAZOS}
    ticket = d.loc[tr][d.loc[tr, "compra"] == 1]["gasto"].mean()

    def politica_modelo(costo):
        esperado = pd.DataFrame({b: MARGEN * s[b] * tasa_compra[b] * ticket - (costo if b != "control" else 0) for b in up.BRAZOS})
        return esperado.idxmax(axis=1).to_numpy()

    pol_m50 = np.where(up.top_k(up_m, 0.5), "mujeres", "control")
    politicas = {
        "Nadie recibe correo": base,
        "Todos reciben el correo de hombre": np.repeat("hombres", len(te)),
        "Todos reciben el correo de mujer": np.repeat("mujeres", len(te)),
        "Correo de mujer al 50% con más uplift": pol_m50,
        "Mitad y mitad al azar": np.where(np.random.default_rng(7).random(len(te)) < 0.5, "hombres", "mujeres"),
        "Modelo: el mejor correo para cada cliente": politica_modelo(COSTO),
    }
    filas_v = []
    for nombre, pol in politicas.items():
        val, lo, hi = up.valor_politica(pol, dt["brazo"], dt["gasto"], costo_por_correo=COSTO, margen=MARGEN, B=500)
        filas_v.append({"politica": nombre, "pct_contactado": float(np.mean(pol != "control")),
                        "visitas_por_mil": up.valor_politica(pol, dt["brazo"], dt["visita"]) * 1000,
                        "gasto_por_mil": up.valor_politica(pol, dt["brazo"], dt["gasto"]) * 1000,
                        "ganancia_por_mil": val * 1000, "ic_inf": lo * 1000, "ic_sup": hi * 1000})
    valor = pd.DataFrame(filas_v)
    v_nadie = valor.loc[0, "ganancia_por_mil"]
    valor["ganancia_extra_vs_nadie"] = valor["ganancia_por_mil"] - v_nadie

    # Sensibilidad al costo por correo: el modelo deja de mandar correos cuando no convienen
    filas_s = []
    for costo in (0.05, 0.25, 0.50, 1.00):
        pol = politica_modelo(costo)
        val = up.valor_politica(pol, dt["brazo"], dt["gasto"], costo_por_correo=costo, margen=MARGEN)
        todos = up.valor_politica(np.repeat("hombres", len(te)), dt["brazo"], dt["gasto"], costo_por_correo=costo, margen=MARGEN)
        filas_s.append({"costo_por_correo": costo, "pct_contactado_modelo": float(np.mean(pol != "control")),
                        "ganancia_modelo_por_mil": val * 1000, "ganancia_todos_hombre_por_mil": todos * 1000,
                        "ganancia_nadie_por_mil": v_nadie})
    sensibilidad = pd.DataFrame(filas_s)

    # Guardar
    T = salida / "tablas"
    bal.to_csv(T / "balance_experimento.csv", index=False)
    ate.to_csv(T / "impacto_promedio.csv", index=False)
    qini.to_csv(T / "coeficiente_qini.csv", index=False)
    deciles.to_csv(T / "uplift_por_decil_correo_mujer.csv", index=False)
    presupuesto.to_csv(T / "presupuesto_correo_mujer.csv", index=False)
    perfil.to_csv(T / "perfil_persuadibles.csv", index=False)
    valor.to_csv(T / "valor_politicas.csv", index=False)
    sensibilidad.to_csv(T / "sensibilidad_costo.csv", index=False)
    pres50 = presupuesto[(presupuesto["fraccion_contactada"] == 0.5)].set_index("enfoque")
    res = {
        "clientes": len(d), "max_dif_estandarizada": float(bal["dif_estandarizada"].abs().max()),
        "impacto": ate.to_dict(orient="records"),
        "qini": qini.to_dict(orient="records"),
        "presupuesto_50": pres50[["visitas_extra_por_mil", "pct_del_efecto_total"]].to_dict(orient="index"),
        "valor": valor.to_dict(orient="records"), "sensibilidad": sensibilidad.to_dict(orient="records"),
        "supuestos": {"margen": MARGEN, "costo_por_correo": COSTO, "ticket_promedio": ticket},
    }
    json.dump(res, open(T / "resultados.json", "w"), indent=2, ensure_ascii=False, default=float)
    if figuras:
        graficar(salida / "reports/figuras", ate, curvas, deciles, deciles_resp, presupuesto, perfil, valor)
    return {"res": res, "balance": bal, "impacto": ate, "qini": qini, "deciles": deciles, "presupuesto": presupuesto,
            "perfil": perfil, "valor": valor, "sensibilidad": sensibilidad, "datos": d}


def graficar(dirf, ate, curvas, deciles, deciles_resp, presupuesto, perfil, valor):
    # Impacto promedio en visitas y gasto
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, (y, tit, esc, fmt) in zip(axes, [("visita", "Visitas extra por cada 100 clientes", 100, "{:+.1f}"),
                                              ("gasto", "Gasto extra por cliente (dólares)", 1, "{:+.2f}")]):
        t = ate[ate["resultado"] == y]
        nombres = [up.NOMBRE_BRAZO[b] for b in t["brazo"]]
        ax.barh(nombres, t["impacto"] * esc, color=[AZUL, NARANJA], height=0.5,
                xerr=[(t["impacto"] - t["ic_inf"]) * esc, (t["ic_sup"] - t["impacto"]) * esc], ecolor=TEXTO2, capsize=3)
        for yy, v in enumerate(t["impacto"] * esc):
            ax.text(v / 2, yy, fmt.format(v), va="center", ha="center", color="white", fontsize=9, fontweight="bold")
        ax.set_title(tit); ax.grid(axis="y", visible=False); ax.axvline(0, color=TEXTO2, lw=0.8)
    fig.suptitle("Impacto promedio de cada correo frente a no enviarlo (con intervalo de 95%)", fontweight="bold", color=TEXTO)
    fig.tight_layout(); fig.savefig(dirf / "impacto_promedio.png"); plt.close(fig)

    # Curva Qini del correo de mujer
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (nombre, (x, q)), color in zip(curvas.items(), [AZUL, NARANJA, GRIS]):
        ax.plot(x * 100, q, color=color, lw=2 if nombre != "Al azar" else 1.5, label=nombre)
    ax.set_xlabel("% de clientes contactados (ordenados por el modelo)")
    ax.set_ylabel("Visitas incrementales acumuladas")
    ax.set_title("Correo de mujer: el uplift encuentra antes a quienes cambian")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(dirf / "curva_qini_correo_mujer.png"); plt.close(fig)

    # Uplift real por decil: modelo de uplift vs modelo de respuesta
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (df, tit, color) in zip(axes, [(deciles, "Ordenando por uplift", AZUL), (deciles_resp, "Ordenando por respuesta", NARANJA)]):
        ax.bar(df["decil"], df["uplift_real"] * 100, color=color, width=0.6)
        ax.set_xticks(df["decil"]); ax.set_xlabel("Decil (1 = el modelo cree que más cambia)")
        ax.set_title(tit); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Visitas extra por cada 100 clientes")
    fig.suptitle("Correo de mujer: efecto real del correo por decil (prueba)", fontweight="bold", color=TEXTO)
    fig.tight_layout(); fig.savefig(dirf / "uplift_por_decil.png"); plt.close(fig)

    # Presupuesto
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for nombre, color in [("Uplift", AZUL), ("Modelo de respuesta", NARANJA), ("Al azar", GRIS)]:
        t = presupuesto[presupuesto["enfoque"] == nombre]
        ax.plot(t["fraccion_contactada"] * 100, t["pct_del_efecto_total"] * 100, color=color, lw=2, marker="o", ms=4, label=nombre)
    ax.plot([0, 100], [0, 100], color=GRIS, lw=0.8, ls=":")
    ax.set_xlabel("% de la base que recibe el correo de mujer")
    ax.set_ylabel("% de las visitas extra que se logran")
    ax.set_title("Cuánto del efecto se logra contactando a una parte")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(dirf / "presupuesto_correo_mujer.png"); plt.close(fig)

    # Valor de las políticas
    fig, ax = plt.subplots(figsize=(8, 3.8))
    t = valor.iloc[::-1]
    ax.barh(t["politica"], t["ganancia_por_mil"], color=[AZUL if "Modelo" in p or "50%" in p else GRIS for p in t["politica"]], height=0.55,
            xerr=[t["ganancia_por_mil"] - t["ic_inf"], t["ic_sup"] - t["ganancia_por_mil"]], ecolor=TEXTO2, capsize=3)
    ax.set_xlabel("Ganancia por cada 1,000 clientes (dólares, IC 95%)")
    ax.set_title("Ganancia de cada forma de enviar la campaña (prueba)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(dirf / "valor_politicas.png"); plt.close(fig)


if __name__ == "__main__":
    out = correr()
    print(out["qini"].round(3).to_string())
    print(out["impacto"].round(4).to_string())
    print(out["presupuesto"][out["presupuesto"]["fraccion_contactada"].isin([0.3, 0.5])].round(3).to_string())
    print(out["perfil"].round(3).to_string())
    print(out["valor"].round(1).to_string())
    print(out["sensibilidad"].round(2).to_string())
    print(out["res"]["max_dif_estandarizada"])
