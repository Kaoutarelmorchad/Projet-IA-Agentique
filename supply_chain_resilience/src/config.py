"""Configuration globale du projet Supply Chain Resilience & Forecasting."""
from pathlib import Path
import json

# ------------------------------------------------------------------ chemins
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
M5_DIR = DATA_RAW / "m5"                  # fichiers Kaggle M5 (réels)
M5_SYN_DIR = DATA_RAW / "m5_synthetic"    # données synthétiques (secours)
AIS_DIR = DATA_RAW / "ais"                # fichiers AIS MarineCadastre (réels)
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
for _p in (M5_DIR, M5_SYN_DIR, AIS_DIR, PROCESSED, MODELS, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# ------------------------------------------------------------------ M5 (demande)
STORE_ID = "CA_1"        # magasin retenu
STATE_ID = "CA"          # état (pour la colonne SNAP)
DEPT_ID = "FOODS_3"      # département retenu
N_ITEMS = 20             # nombre de produits (les plus vendus, peu intermittents)
HORIZON = 28             # horizon de prévision / simulation (jours)
M5_REQUIRED = ["calendar.csv", "sell_prices.csv"]
M5_SALES_CANDIDATES = ["sales_train_evaluation.csv", "sales_train_validation.csv"]


def find_sales_file(directory):
    for name in M5_SALES_CANDIDATES:
        if (Path(directory) / name).exists():
            return Path(directory) / name
    return None


def m5_real_available():
    return (all((M5_DIR / f).exists() for f in M5_REQUIRED)
            and find_sales_file(M5_DIR) is not None)


def get_m5_dir():
    """Dossier M5 réel s'il est complet, sinon le dossier de données synthétiques."""
    return M5_DIR if m5_real_available() else M5_SYN_DIR


# ------------------------------------------------------------------ AIS (signaux externes)
AIS_DAYS = ["2023-01-01", "2023-01-02", "2023-01-03"]   # jours à télécharger
AIS_URL = ("https://coast.noaa.gov/htdata/CMSP/AISDataHandler/"
           "{year}/AIS_{year}_{month}_{day}.zip")
# Zone portuaire : Los Angeles / Long Beach (modifiable)
PORT_BBOX = dict(lat_min=33.50, lat_max=33.80, lon_min=-118.50, lon_max=-118.10)
CARGO_TANKER_TYPES = (70, 89)      # codes AIS 70-79 cargo, 80-89 tanker
AIS_ZONE_FILE = PROCESSED / "ais_port_zone.parquet"

# ------------------------------------------------------------------ chaîne d'approvisionnement
BASE_LEAD_TIME = 7        # délai fournisseur nominal (jours)
SIM_RUNS = 200            # répétitions Monte-Carlo
SERVICE_TARGET = 0.95     # taux de service cible (fill rate)

# ------------------------------------------------------------------ traçabilité de l'origine des données
_SOURCE_FILE = PROCESSED / "data_source.json"


def get_data_source():
    if _SOURCE_FILE.exists():
        return json.loads(_SOURCE_FILE.read_text())
    return {"m5": "inconnu", "ais": "inconnu"}


def set_data_source(key, value):
    d = get_data_source()
    d[key] = value
    _SOURCE_FILE.write_text(json.dumps(d, indent=2))
