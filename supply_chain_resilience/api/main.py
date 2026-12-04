"""API FastAPI du système multi-agents.

Lancer (depuis la racine du projet) :
    uvicorn api.main:app --reload --port 8000
Documentation interactive : http://localhost:8000/docs
"""
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import get_data_source
from src.ais import collecteur_signaux_externes
from src.forecasting import load_model, forecast_future
from src.graph import run_pipeline
from src.optimizer import STRATEGY_LABELS

app = FastAPI(title="Supply Chain Resilience & Forecasting",
              description="Système multi-agents : prévision, signaux AIS, simulation de rupture, contingence.",
              version="1.0")


class Scenario(BaseModel):
    delay_days: Optional[float] = Field(None, ge=0, le=30, description="Retard forcé (jours). Vide = signal AIS.")
    demand_multiplier: float = Field(1.0, gt=0, le=3)
    n_runs: int = Field(100, ge=20, le=1000)
    items: Optional[List[str]] = None
    target_fill: float = Field(0.95, gt=0, le=1)


def _clean(df):
    return df.replace({np.nan: None}).to_dict(orient="records")


@app.get("/health")
def health():
    return {"status": "ok", "data_source": get_data_source()}


@app.get("/signal")
def signal(delay_days: Optional[float] = None):
    """Signal externe (Agent 1) : AIS, ou retard forcé via ?delay_days=."""
    return collecteur_signaux_externes(force_delay=delay_days)


@app.get("/forecast/{item_id}")
def forecast(item_id: str):
    """Prévision de demande à 28 jours (Agent 2)."""
    b = load_model()
    if item_id not in b["items"]:
        raise HTTPException(404, f"Produit inconnu. Produits disponibles : {b['items']}")
    f = forecast_future(b["model"], b["items"])
    f = f[f["item_id"] == item_id].copy()
    f["date"] = f["date"].dt.strftime("%Y-%m-%d")
    return {"item_id": item_id, "sigma": b["sigma"][item_id], "forecast": _clean(f)}


@app.post("/run")
def run(s: Scenario):
    """Exécute le graphe complet (agents 1 à 4) pour un scénario."""
    out = run_pipeline(s.model_dump())
    resp = {"signal": out["signal"], "alerts": _clean(out["alerts"]), "report": out["report"], "log": out["log"]}
    if "recommendation" in out:
        rec = out["recommendation"].copy()
        rec["strategy_label"] = rec["strategy"].map(STRATEGY_LABELS)
        resp["recommendation"] = _clean(rec)
        resp["strategies_summary"] = _clean(out["summary"])
        resp["best_global_strategy"] = STRATEGY_LABELS[out["best_global"]]
    return resp
