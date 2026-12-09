
"""Génération des signaux de demande de l'Agent 2."""

from datetime import datetime, timezone
import json

from src.agent2.config import (
    AGENT_NAME,
    AGENT_VERSION,
    FORECAST_JSON_PATH,
)


def generate_demand_signals(forecast_data):
    """
    Transforme les prévisions quotidiennes et par catégorie
    en signaux structurés destinés à l'Agent 3.
    """

    metadata = forecast_data.get("metadata", {})
    summary = forecast_data.get("summary", {})

    daily_forecasts = forecast_data.get("daily_forecasts", [])
    category_forecasts = forecast_data.get("category_forecasts", [])

    if not daily_forecasts:
        raise ValueError("Aucune prévision quotidienne disponible.")

    if not category_forecasts:
        raise ValueError("Aucune prévision par catégorie disponible.")

    daily_signals = []

    for item in daily_forecasts:
        daily_signals.append({
            "signal_id": f"DEMAND_DAILY_{item['date']}",
            "signal_type": "daily_demand_forecast",
            "date": item["date"],
            "predicted_sales": float(
                item["total_predicted_sales"]
            ),
            "source_agent": AGENT_NAME,
            "model": metadata.get("model"),
        })

    category_signals = []

    for item in category_forecasts:
        category_signals.append({
            "signal_id": (
                f"DEMAND_CATEGORY_{item['category']}"
            ),
            "signal_type": "category_demand_forecast",
            "category": item["category"],
            "predicted_sales": float(
                item["total_predicted_sales"]
            ),
            "source_agent": AGENT_NAME,
            "model": metadata.get("model"),
        })

    signal_data = {
        "metadata": {
            "agent": AGENT_NAME,
            "version": AGENT_VERSION,
            "signal_type": "demand_forecasts",
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "forecast_origin": metadata.get("forecast_origin"),
            "forecast_start": metadata.get("forecast_start"),
            "forecast_end": metadata.get("forecast_end"),
            "forecast_horizon_days": metadata.get(
                "forecast_horizon_days"
            ),
            "dataset": metadata.get("dataset"),
            "scope": metadata.get("scope"),
        },
        "summary": {
            "total_predicted_sales": summary.get(
                "total_predicted_sales"
            ),
            "average_daily_predicted_sales": summary.get(
                "average_daily_predicted_sales"
            ),
            "daily_signal_count": len(daily_signals),
            "category_signal_count": len(category_signals),
        },
        "daily_signals": daily_signals,
        "category_signals": category_signals,
    }

    return signal_data


def save_demand_signals(signal_data, output_path=None):
    """Enregistre les signaux dans un fichier JSON."""

    if output_path is None:
        output_path = FORECAST_JSON_PATH.parent / (
            "agent2_demand_signals.json"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            signal_data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("Signaux enregistrés :", output_path)
    print(
        "Signaux quotidiens :",
        len(signal_data["daily_signals"])
    )
    print(
        "Signaux par catégorie :",
        len(signal_data["category_signals"])
    )

    return output_path
