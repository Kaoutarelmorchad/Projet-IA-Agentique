"""Interface Streamlit.  Lancer (depuis la racine du projet) :  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import SERVICE_TARGET, get_data_source
from src.forecasting import load_model, load_history
from src.graph import run_pipeline
from src.optimizer import STRATEGY_LABELS

st.set_page_config(page_title="Supply Chain Resilience", page_icon="🚢", layout="wide")
st.title("🚢 Prévision et résilience de la chaîne d'approvisionnement")
st.caption("Système multi-agents : Collecteur de signaux (AIS) · Prévisionniste · Simulateur de rupture · Optimiseur de contingence")

try:
    bundle = load_model()
except Exception:
    st.error("Modèle introuvable : exécutez d'abord les notebooks 00 à 02.")
    st.stop()

src = get_data_source()
if "synth" in str(src):
    st.warning(f"Données utilisées : {src} – résultats de démonstration.")

with st.sidebar:
    st.header("Scénario")
    mode = st.radio("Source du retard", ["Signal AIS (Agent 1)", "Scénario manuel"])
    delay = st.slider("Retard (jours)", 0.0, 21.0, 6.0, 0.5) if mode == "Scénario manuel" else None
    mult = st.slider("Multiplicateur de demande", 0.7, 1.5, 1.0, 0.05)
    target = st.slider("Taux de service cible", 0.80, 0.99, float(SERVICE_TARGET), 0.01)
    n_runs = st.select_slider("Simulations Monte-Carlo", [50, 100, 200, 400], value=100)
    items = st.multiselect("Produits", bundle["items"], default=bundle["items"])
    go_btn = st.button("▶ Lancer l'analyse", type="primary")

if go_btn or "out" not in st.session_state:
    with st.spinner("Exécution des agents…"):
        st.session_state["out"] = run_pipeline({"delay_days": delay, "demand_multiplier": mult, "n_runs": n_runs,
                                                "items": items or None, "target_fill": target})
out = st.session_state["out"]
sig = out["signal"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Retard estimé", f"{sig['delay_days']} j")
c2.metric("Sévérité du signal", sig["severity"])
n_risk = int(out["alerts"]["alerte"].isin(["Élevé", "Critique"]).sum())
c3.metric("Produits à risque", f"{n_risk} / {len(out['alerts'])}")
c4.metric("Stratégie recommandée", STRATEGY_LABELS[out["best_global"]].split(" (")[0] if "best_global" in out else "Aucune action")
st.info(sig["explanation"])

tab1, tab2, tab3, tab4 = st.tabs(["🚨 Alertes", "📈 Stocks simulés", "⚖️ Stratégies", "📝 Rapport"])

with tab1:
    al = out["alerts"].copy()
    al["fill_rate"] = (al["fill_rate"] * 100).round(1)
    al["p_stockout"] = (al["p_stockout"] * 100).round(0)
    st.dataframe(al.rename(columns={"fill_rate": "taux de service (%)", "p_stockout": "P(rupture) (%)",
                                    "stockout_day_median": "jour médian de rupture", "lost_units": "unités perdues"}),
                 hide_index=True)

with tab2:
    it = st.selectbox("Produit", out["alerts"]["item_id"].tolist())
    fig = go.Figure()
    strat_list = ["S0_aucune"]
    if "recommendation" in out:
        strat_list.append(out["recommendation"].set_index("item_id").loc[it, "strategy"])
    for name, color in zip(strat_list, ["crimson", "seagreen"]):
        c = out["curves"][(it, name)]
        x = list(range(len(c["q50"])))
        fig.add_trace(go.Scatter(x=x + x[::-1], y=list(c["q90"]) + list(c["q10"])[::-1], fill="toself", opacity=0.25,
                                 fillcolor=color, line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=c["q50"], name=STRATEGY_LABELS[name], line=dict(color=color)))
    fig.add_hline(y=0, line_dash="dot")
    fig.update_layout(title=f"{it} – stock médian et bande 10–90 %", xaxis_title="jour", yaxis_title="stock (unités)")
    st.plotly_chart(fig)

with tab3:
    if "summary" in out:
        s = out["summary"]
        st.plotly_chart(px.bar(s, x="label", y="cost_total", color="fill_rate", title="Coût total par stratégie (tous produits)"))
        rec = out["recommendation"].copy()
        rec["stratégie"] = rec["strategy"].map(STRATEGY_LABELS)
        st.dataframe(rec[["item_id", "stratégie", "fill_rate_base", "fill_rate", "cost_base", "cost_total", "gain"]].round(3),
                     hide_index=True)
    else:
        st.success("Risque faible : aucune stratégie corrective nécessaire.")

with tab4:
    st.code(out["report"], language=None)
    with st.expander("Journal d'exécution des agents"):
        st.write("\n".join(out["log"]))
