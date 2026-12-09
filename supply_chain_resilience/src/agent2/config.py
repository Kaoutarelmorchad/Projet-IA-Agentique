
from pathlib import Path

# ============================================================
# CONFIGURATION GÉNÉRALE DE L'AGENT 2
# ============================================================

# Racine du projet supply_chain_resilience
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Dossiers principaux
DATA_DIR = PROJECT_DIR / "data" / "m5"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "agent2"

MODEL_DIR = OUTPUT_DIR / "models"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
PREPARED_DATA_DIR = OUTPUT_DIR / "m5_prepared_parts"

# Modèle Random Forest entraîné
MODEL_PATH = MODEL_DIR / "random_forest_final.joblib"

# Fichier de prévisions final
FORECAST_JSON_PATH = (
    FORECAST_DIR / "agent2_demand_forecasts.json"
)

FORECAST_CSV_PATH = (
    FORECAST_DIR / "m5_forecasts_600_series.csv"
)

# Fichiers de données M5
SALES_FILE = DATA_DIR / "sales_train_evaluation.csv"
CALENDAR_FILE = DATA_DIR / "calendar.csv"
PRICES_FILE = DATA_DIR / "sell_prices.csv"

# Paramètres de prévision
FORECAST_HORIZON = 28
RANDOM_STATE = 42

# Métadonnées
AGENT_NAME = "Agent 2 - Prévisionniste-Demande"
AGENT_VERSION = "1.0.0"
MODEL_NAME = "RandomForestRegressor"

# Variables explicatives dans le même ordre
# que celui utilisé pendant l'entraînement.
FEATURE_COLUMNS = [
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_7",
    "dayofweek", "dayofmonth", "dayofyear", "month", "year",
    "is_weekend", "event_1", "event_2", "snap", "sell_price",
    "price_available", "cat_id_code", "dept_id_code",
    "store_id_code", "state_id_code"
]
