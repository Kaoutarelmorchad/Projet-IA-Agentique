"""Orchestration LangGraph des 4 agents (+ nœud de rapport)."""
import os, json, operator
from typing import Annotated, Any, TypedDict
import numpy as np
import pandas as pd
from langgraph.graph import StateGraph, START, END
from .config import *
from .ais import collecteur_signaux_externes
from .forecasting import load_model, forecast_future
from .optimizer import (evaluate_portfolio, build_alerts, recommend, portfolio_summary,
                        best_global_strategy, STRATEGY_LABELS)

GEMINI_MODEL = "gemini-2.5-flash"      # modifiable


class SupplyState(TypedDict, total=False):
    scenario: dict            # {"delay_days": float|None, "demand_multiplier": float, "n_runs": int, "items": list|None, "target_fill": float}
    signal: dict
    forecast: Any
    sigma: dict
    baseline: Any
    alerts: Any
    results: Any
    curves: Any
    recommendation: Any
    summary: Any
    best_global: str
    report: str
    log: Annotated[list, operator.add]


# ----------------------------------------------------------------- Agent 1
def node_collecteur(state):
    sc = state.get("scenario", {})
    sig = collecteur_signaux_externes(force_delay=sc.get("delay_days"))
    return {"signal": sig, "log": [f"[Agent 1] signal ({sig['source']}) : retard {sig['delay_days']} j, sévérité {sig['severity']}"]}


# ----------------------------------------------------------------- Agent 2
def node_prevision(state):
    sc = state.get("scenario", {})
    bundle = load_model()
    items = sc.get("items") or bundle["items"]
    fc = forecast_future(bundle["model"], bundle["items"])
    fc = fc[fc["item_id"].isin(items)].copy()
    mult = float(sc.get("demand_multiplier", 1.0))
    fc["yhat"] = fc["yhat"] * mult
    return {"forecast": fc, "sigma": bundle["sigma"],
            "log": [f"[Agent 2] prévision {len(items)} produits x {fc['date'].nunique()} jours (x{mult} demande)"]}


# ----------------------------------------------------------------- Agent 3
def node_simulateur(state):
    sc = state.get("scenario", {})
    delay = state["signal"]["delay_days"]
    res, curves = evaluate_portfolio(state["forecast"], state["sigma"], delay,
                                     strategies=["S0_aucune"], n_runs=sc.get("n_runs", SIM_RUNS))
    alerts = build_alerts(res)
    n_risk = int(alerts["alerte"].isin(["Élevé", "Critique"]).sum())
    return {"baseline": res, "alerts": alerts, "curves": curves,
            "log": [f"[Agent 3] simulation SimPy : {n_risk} produit(s) à risque élevé/critique"]}


def route_after_simulation(state):
    return "optimiseur" if state["alerts"]["alerte"].isin(["Élevé", "Critique"]).any() else "rapport"


# ----------------------------------------------------------------- Agent 4
def node_optimiseur(state):
    sc = state.get("scenario", {})
    delay = state["signal"]["delay_days"]
    res, curves = evaluate_portfolio(state["forecast"], state["sigma"], delay, n_runs=sc.get("n_runs", SIM_RUNS))
    target = sc.get("target_fill", SERVICE_TARGET)
    rec = recommend(res, target)
    summ = portfolio_summary(res)
    best = best_global_strategy(summ, target)
    return {"results": res, "curves": curves, "recommendation": rec, "summary": summ, "best_global": best,
            "log": [f"[Agent 4] 6 stratégies évaluées ; meilleure stratégie globale : {STRATEGY_LABELS[best]}"]}


# ----------------------------------------------------------------- Rapport
def llm_narrative(facts, model=GEMINI_MODEL):
    """Résumé en langage naturel via l'API Gemini (optionnel : clé GOOGLE_API_KEY)."""
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        return None
    try:
        import requests
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        prompt = ("Tu es analyste supply chain. Rédige en français un résumé exécutif de 5 lignes maximum, "
                  "factuel, à partir de ces données :\n" + facts)
        r = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=30)
        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:                      # le rapport reste disponible sans LLM
        return None


def node_rapport(state):
    sig, alerts = state["signal"], state["alerts"]
    lines = [f"RAPPORT DE RÉSILIENCE – {sig['timestamp']}",
             f"Signal externe ({sig['source']}) : {sig['explanation']}",
             f"Produits par niveau d'alerte : {alerts['alerte'].value_counts().to_dict()}"]
    worst = alerts[alerts["alerte"] != "Faible"].head(3)
    for _, r in worst.iterrows():
        d = r["stockout_day_median"]
        lines.append(f"  - {r['item_id']} : taux de service {r['fill_rate']:.1%}"
                     + (f", rupture attendue vers J+{d:.0f}" if not np.isnan(d) else ""))
    if "recommendation" in state:
        rec, best = state["recommendation"], state["best_global"]
        s = state["summary"].set_index("strategy")
        base_cost = s.loc["S0_aucune", "cost_total"]
        lines += [f"Stratégie globale recommandée : {STRATEGY_LABELS[best]}",
                  f"  coût total {s.loc[best, 'cost_total']:.0f} contre {base_cost:.0f} sans action "
                  f"(économie {base_cost - s.loc[best, 'cost_total']:.0f}) ; "
                  f"taux de service {s.loc[best, 'fill_rate']:.1%} contre {s.loc['S0_aucune', 'fill_rate']:.1%}",
                  "Recommandation par produit (top 5 gains) : "
                  + "; ".join(f"{r.item_id}→{r.strategy.split('_', 1)[1]}" for r in rec.head(5).itertuples())]
    else:
        lines.append("Aucune action corrective nécessaire : risque de rupture faible.")
    text = "\n".join(lines)
    nar = llm_narrative(text)
    if nar:
        text += "\n\nRésumé (Gemini) :\n" + nar
    return {"report": text, "log": ["[Rapport] généré"]}


# ----------------------------------------------------------------- Graphe
def build_graph():
    g = StateGraph(SupplyState)
    g.add_node("collecteur", node_collecteur)
    g.add_node("prevision", node_prevision)
    g.add_node("simulateur", node_simulateur)
    g.add_node("optimiseur", node_optimiseur)
    g.add_node("rapport", node_rapport)
    g.add_edge(START, "collecteur")          # agents 1 et 2 s'exécutent en parallèle
    g.add_edge(START, "prevision")
    g.add_edge(["collecteur", "prevision"], "simulateur")
    g.add_conditional_edges("simulateur", route_after_simulation,
                            {"optimiseur": "optimiseur", "rapport": "rapport"})
    g.add_edge("optimiseur", "rapport")
    g.add_edge("rapport", END)
    return g.compile()


def run_pipeline(scenario=None):
    return build_graph().invoke({"scenario": scenario or {}, "log": []})
