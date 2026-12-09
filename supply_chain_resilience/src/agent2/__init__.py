
"""Agent 2 - Prévisionniste de la demande."""

from src.agent2.agent import DemandForecastingAgent
from src.agent2.data_processing import (
    load_agent2_data,
    load_forecast_csv,
    load_forecast_json,
    validate_forecasts,
)
from src.agent2.evaluation import evaluate_forecasts
from src.agent2.forecasting import (
    get_forecast_summary,
    load_model,
    predict,
)
from src.agent2.signal_generator import (
    generate_demand_signals,
    save_demand_signals,
)

__version__ = "1.0.0"

__all__ = [
    "DemandForecastingAgent",
    "load_agent2_data",
    "load_forecast_csv",
    "load_forecast_json",
    "validate_forecasts",
    "evaluate_forecasts",
    "get_forecast_summary",
    "load_model",
    "predict",
    "generate_demand_signals",
    "save_demand_signals",
]
