"""Agent 4 – Optimiseur-Contingence : compare les stratégies et recommande la meilleure."""
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from .config import *
from .simulation import make_base_params, simulate

STRATEGY_LABELS = {
    "S0_aucune": "Aucune action (approche réactive)",
    "S1_stock_securite": "Augmenter le stock de sécurité",
    "S2_fournisseur_alternatif": "Fournisseur alternatif (commande d'urgence)",
    "S3_changement_itineraire": "Changement d'itinéraire",
    "S4_acceleration": "Accélération des livraisons",
    "S5_combinee": "Combinaison : stock de sécurité + fournisseur alternatif",
}


@dataclass
class StrategyConfig:
    ss_coverage: float = 1.0          # part du retard estimé couverte par du stock supplémentaire
    alt_lead_time: float = 4          # délai du fournisseur alternatif (jours)
    alt_premium: float = 0.12         # surcoût unitaire du fournisseur alternatif
    alt_fixed_cost: float = 30.0      # coût fixe (qualification, administration)
    reroute_recovery: float = 0.5     # part du retard récupérée par le détour
    reroute_surcharge: float = 0.04
    reroute_fixed_cost: float = 20.0
    expedite_days: float = 4          # jours gagnés par transport accéléré
    expedite_surcharge: float = 0.15
    expedite_fixed_cost: float = 10.0


def make_strategies(base, mu, delay_days, cfg=None):
    """Déclinaison des 6 stratégies à partir des paramètres de base d'un produit."""
    cfg = cfg or StrategyConfig()
    mean_d = float(np.mean(mu))
    extra = mean_d * delay_days * cfg.ss_coverage
    s1 = replace(base, reorder_point=base.reorder_point + extra, order_up_to=base.order_up_to + extra)
    emergency = ((mean_d * (delay_days + 3), cfg.alt_lead_time, cfg.alt_premium),)
    s2 = replace(base, emergency_orders=emergency, fixed_cost=cfg.alt_fixed_cost)
    s3 = replace(base, delay_factor=1 - cfg.reroute_recovery, surcharge_rate=cfg.reroute_surcharge,
                 surcharge_until=base.disruption_end, fixed_cost=cfg.reroute_fixed_cost)
    s4 = replace(base, lead_reduction=cfg.expedite_days, surcharge_rate=cfg.expedite_surcharge,
                 surcharge_until=base.disruption_end, fixed_cost=cfg.expedite_fixed_cost)
    s5 = replace(s1, emergency_orders=emergency, fixed_cost=cfg.alt_fixed_cost)
    return {"S0_aucune": base, "S1_stock_securite": s1, "S2_fournisseur_alternatif": s2,
            "S3_changement_itineraire": s3, "S4_acceleration": s4, "S5_combinee": s5}


def item_inputs(forecast, sigma, item):
    f = forecast[forecast["item_id"] == item].sort_values("date")
    mu = f["yhat"].to_numpy()
    price = float(f["sell_price"].iloc[-1])
    sig = max(float(sigma.get(item, 1.0)), 1.0)
    return mu, sig, price


def evaluate_item(item, mu, sig, price, delay_days, strategies=None, n_runs=SIM_RUNS, cfg=None, seed=SEED):
    base = make_base_params(mu, sig, price, delay_days=delay_days)
    strat = make_strategies(base, mu, delay_days, cfg)
    names = strategies or list(strat)
    rows, curves = [], {}
    for name in names:
        r = simulate(mu, sig, strat[name], n_runs=n_runs, seed=seed)
        curves[(item, name)] = {k: r.pop(k) for k in ("q10", "q50", "q90", "first_stockout_days")}
        rows.append({"item_id": item, "strategy": name, **r})
    return rows, curves


def evaluate_portfolio(forecast, sigma, delay_days, items=None, strategies=None, n_runs=SIM_RUNS, cfg=None):
    items = items or sorted(forecast["item_id"].unique())
    rows, curves = [], {}
    for it in items:
        mu, sig, price = item_inputs(forecast, sigma, it)
        r, c = evaluate_item(it, mu, sig, price, delay_days, strategies, n_runs, cfg)
        rows += r
        curves.update(c)
    return pd.DataFrame(rows), curves


def alert_level(fill_rate):
    """Niveau d'alerte fondé sur le taux de service attendu (fill rate) sous la perturbation."""
    return ("Critique" if fill_rate < 0.85 else "Élevé" if fill_rate < 0.95
            else "Modéré" if fill_rate < 0.98 else "Faible")


def build_alerts(results):
    b = results[results["strategy"] == "S0_aucune"].copy()
    b["alerte"] = b["fill_rate"].apply(alert_level)
    return b[["item_id", "alerte", "p_stockout", "stockout_day_median", "fill_rate", "lost_units"]] \
        .sort_values("fill_rate").reset_index(drop=True)


def recommend(results, target_fill=SERVICE_TARGET):
    """Par produit : stratégie la moins coûteuse respectant le service cible ;
    à défaut, celle qui maximise le taux de service."""
    rec = []
    for item, g in results.groupby("item_id"):
        ok = g[g["fill_rate"] >= target_fill]
        best = ok.sort_values("cost_total").iloc[0] if len(ok) else g.sort_values(["fill_rate", "cost_total"], ascending=[False, True]).iloc[0]
        base = g[g["strategy"] == "S0_aucune"].iloc[0]
        rec.append({"item_id": item, "strategy": best["strategy"], "respecte_cible": bool(len(ok)),
                    "p_stockout": best["p_stockout"], "p_stockout_base": base["p_stockout"],
                    "fill_rate": best["fill_rate"], "fill_rate_base": base["fill_rate"],
                    "cost_total": best["cost_total"], "cost_base": base["cost_total"],
                    "gain": base["cost_total"] - best["cost_total"]})
    return pd.DataFrame(rec).sort_values("gain", ascending=False).reset_index(drop=True)


def portfolio_summary(results):
    """Agrégat par stratégie appliquée à tous les produits."""
    g = results.groupby("strategy").agg(p_stockout=("p_stockout", "mean"), fill_rate=("fill_rate", "mean"),
                                        lost_units=("lost_units", "sum"), cost_total=("cost_total", "sum"),
                                        cost_strategy=("cost_strategy", "sum")).reset_index()
    g["label"] = g["strategy"].map(STRATEGY_LABELS)
    return g.sort_values("cost_total").reset_index(drop=True)


def best_global_strategy(summary, target_fill=SERVICE_TARGET):
    ok = summary[summary["fill_rate"] >= target_fill]
    return (ok.sort_values("cost_total") if len(ok) else summary.sort_values("fill_rate", ascending=False)).iloc[0]["strategy"]
