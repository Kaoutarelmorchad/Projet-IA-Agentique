"""Agent 3 – Simulateur-Rupture : stock d'un produit simulé avec SimPy (Monte-Carlo)."""
from dataclasses import dataclass, replace
import numpy as np
import simpy
from .config import *


@dataclass
class SimParams:
    horizon: int = HORIZON
    init_stock: float = 0.0
    base_lead_time: float = BASE_LEAD_TIME
    lead_time_noise: float = 1.0       # écart-type du délai nominal (jours)
    delay_days: float = 0.0            # retard moyen causé par la perturbation (jours)
    delay_cv: float = 0.3              # incertitude relative du retard
    disruption_end: int = 14           # les commandes passées avant ce jour sont impactées
    delay_factor: float = 1.0          # 0.5 => le retard est réduit de moitié (changement d'itinéraire)
    lead_reduction: float = 0.0        # jours gagnés (accélération)
    reorder_point: float = 0.0
    order_up_to: float = 0.0
    review_period: int = 1
    in_transit: tuple = ()             # ((quantité, jour d'arrivée prévu), ...)
    emergency_orders: tuple = ()       # ((quantité, délai, surcoût relatif), ...) fournisseur alternatif
    surcharge_rate: float = 0.0        # surcoût relatif sur les envois pendant la perturbation
    surcharge_until: int = 0
    fixed_cost: float = 0.0            # coût fixe de la stratégie
    unit_price: float = 1.0
    unit_cost_rate: float = 0.7        # coût d'achat = 70 % du prix de vente
    holding_rate_day: float = 0.002    # coût de possession / jour (fraction du coût unitaire)
    stockout_cost_rate: float = 0.5    # pénalité de vente perdue (fraction du prix)
    order_cost: float = 5.0            # coût fixe par commande


def default_policy(mu, sigma, base_lead_time=BASE_LEAD_TIME, z=1.65, cycle_days=7):
    """Politique (s, S) : point de commande = demande sur le délai + stock de sécurité."""
    mean_d = float(np.mean(mu))
    ss = z * sigma * np.sqrt(base_lead_time)
    rop = mean_d * base_lead_time + ss
    return {"safety_stock": ss, "reorder_point": rop, "order_up_to": rop + mean_d * cycle_days}


def make_base_params(mu, sigma, price, delay_days=0.0, initial_cover_days=10, **kw):
    """Paramètres de base d'un produit : stock initial, politique, commande déjà en mer."""
    mean_d = float(np.mean(mu))
    pol = default_policy(mu, sigma, kw.get("base_lead_time", BASE_LEAD_TIME))
    return SimParams(horizon=len(mu), init_stock=mean_d * initial_cover_days,
                     reorder_point=pol["reorder_point"], order_up_to=pol["order_up_to"],
                     in_transit=((mean_d * 7, 4),), delay_days=delay_days, unit_price=float(price), **kw)


def _simulate_once(mu, sigma, p, rng):
    env = simpy.Environment()
    st = {"stock": float(p.init_stock), "on_order": 0.0, "lost": 0.0, "demand": 0.0, "n_orders": 0,
          "first_stockout": None, "hold": 0.0, "surcharge": 0.0, "path": []}
    unit_cost = p.unit_price * p.unit_cost_rate

    def sample_lead(t_order, base):
        L = base + rng.normal(0, p.lead_time_noise)
        if t_order < p.disruption_end:
            if p.delay_days > 0:
                L += max(0.0, rng.normal(p.delay_days, p.delay_cv * p.delay_days)) * p.delay_factor
            L -= p.lead_reduction
        return max(1, int(round(L)))

    def shipment(qty, arrival_day):
        # arrive à (jour + 0.25) : avant la demande du jour (jour + 0.5)
        yield env.timeout(max(arrival_day + 0.25 - env.now, 0))
        st["stock"] += qty
        st["on_order"] -= qty

    # commandes déjà en transit (navires en mer, impactés par la perturbation)
    for qty, eta in p.in_transit:
        st["on_order"] += qty
        if p.surcharge_until > 0:
            st["surcharge"] += qty * unit_cost * p.surcharge_rate
        env.process(shipment(qty, sample_lead(0, eta)))
    # commandes d'urgence (fournisseur alternatif) : non impactées par la perturbation
    for qty, lead, sur in p.emergency_orders:
        st["on_order"] += qty
        st["surcharge"] += qty * unit_cost * sur
        env.process(shipment(qty, max(1, int(round(lead + rng.normal(0, 0.5))))))

    def clock():
        yield env.timeout(0.5)
        for t in range(p.horizon):
            d = max(0.0, round(rng.normal(mu[t], sigma)))
            served = min(st["stock"], d)
            st["stock"] -= served
            st["lost"] += d - served
            st["demand"] += d
            if d > served and st["first_stockout"] is None:
                st["first_stockout"] = t
            if t % p.review_period == 0:
                ip = st["stock"] + st["on_order"]
                if ip <= p.reorder_point and p.order_up_to - ip > 0:
                    q = p.order_up_to - ip
                    st["on_order"] += q
                    st["n_orders"] += 1
                    if t < p.surcharge_until:
                        st["surcharge"] += q * unit_cost * p.surcharge_rate
                    env.process(shipment(q, t + sample_lead(t, p.base_lead_time)))
            st["hold"] += st["stock"]
            st["path"].append(st["stock"])
            yield env.timeout(1)

    env.process(clock())
    env.run(until=p.horizon + 1)
    return st


def simulate(mu, sigma, params, n_runs=SIM_RUNS, seed=SEED, keep_paths=True):
    """Monte-Carlo : n_runs simulations SimPy. Retourne indicateurs de risque et de coût."""
    mu = np.asarray(mu, float)
    p = replace(params, horizon=len(mu))
    rng = np.random.default_rng(seed)
    runs = [_simulate_once(mu, sigma, p, rng) for _ in range(n_runs)]
    unit_cost = p.unit_price * p.unit_cost_rate
    fso = np.array([r["first_stockout"] if r["first_stockout"] is not None else np.nan for r in runs])
    lost = np.array([r["lost"] for r in runs])
    dem = np.array([r["demand"] for r in runs])
    hold = np.array([r["hold"] for r in runs]) * unit_cost * p.holding_rate_day
    stockout_cost = lost * p.unit_price * p.stockout_cost_rate
    order_cost = np.array([r["n_orders"] for r in runs]) * p.order_cost
    surcharge = np.array([r["surcharge"] for r in runs])
    total = hold + stockout_cost + order_cost + surcharge + p.fixed_cost
    paths = np.array([r["path"] for r in runs])
    out = {
        "p_stockout": float(np.mean(~np.isnan(fso))),
        "fill_rate": float(np.mean(1 - lost / np.maximum(dem, 1))),
        "lost_units": float(lost.mean()),
        "stockout_day_median": float(np.nanmedian(fso)) if np.any(~np.isnan(fso)) else np.nan,
        "stockout_day_p10": float(np.nanpercentile(fso, 10)) if np.any(~np.isnan(fso)) else np.nan,
        "avg_inventory": float(paths.mean()),
        "cost_holding": float(hold.mean()), "cost_stockout": float(stockout_cost.mean()),
        "cost_orders": float(order_cost.mean()),
        "cost_strategy": float(surcharge.mean() + p.fixed_cost),
        "cost_total": float(total.mean()),
    }
    if keep_paths:
        out["q10"], out["q50"], out["q90"] = (np.percentile(paths, q, axis=0) for q in (10, 50, 90))
        out["first_stockout_days"] = fso
    return out
