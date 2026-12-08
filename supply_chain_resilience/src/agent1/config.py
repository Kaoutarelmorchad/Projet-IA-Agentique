
"""Configuration centrale de l'Agent 1 - Collecteur de signaux externes.

Ce module centralise les chemins, les paramètres de traitement et
les informations du contrat JSON. Il ne réalise aucun traitement.
"""

from pathlib import Path


# ---------------------------------------------------------------------
# 1. Chemins du projet
# ---------------------------------------------------------------------

# Racine du projet : dossier contenant src/, data/, outputs/, tests/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
AIS_DATA_DIR = DATA_DIR / "ais"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Fichier AIS source
AIS_SOURCE_FILE = AIS_DATA_DIR / "1499365.csv"

# Fichiers intermédiaires et résultats
CLEANED_AIS_FILE = OUTPUT_DIR / "cleaned_ais.csv"
WAITING_SEQUENCES_FILE = OUTPUT_DIR / "waiting_sequences.csv"
ANOMALIES_FILE = OUTPUT_DIR / "anomalies.csv"
CONGESTION_HOURLY_FILE = OUTPUT_DIR / "congestion_hourly.csv"
MARITIME_RISK_INDICATORS_FILE = OUTPUT_DIR / "maritime_risk_indicators.csv"

# Contrat de sortie de l'Agent 1
AGENT1_SIGNALS_FILE = OUTPUT_DIR / "agent1_signals.json"


# ---------------------------------------------------------------------
# 2. Identité et contrat de l'agent
# ---------------------------------------------------------------------

AGENT_ID = "agent1_collecteur_signaux_externes"
SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------
# 3. Période d'étude
# ---------------------------------------------------------------------

STUDY_START_DATE = "2026-06-01"
STUDY_END_DATE = "2026-06-30"

# Les dates AIS sont interprétées en UTC dans le projet.
TIMEZONE = "UTC"


# ---------------------------------------------------------------------
# 4. Zone géographique étudiée
# ---------------------------------------------------------------------

# Zone géographique utilisée dans l'analyse exploratoire.
# Il s'agit d'une bounding box, et non des limites officielles du port.

GEO_BOUNDS = {
    "longitude_min": -118.35,
    "longitude_max": -118.00,
    "latitude_min": 33.60,
    "latitude_max": 33.82,
}


# ---------------------------------------------------------------------
# 5. Paramètres d'analyse des attentes
# ---------------------------------------------------------------------

# Seuil minimal de durée utilisé dans la constitution des séquences.
MIN_WAITING_DURATION_MINUTES = 30

# Seuil maximal d'écart entre deux observations pour conserver
# une séquence d'attente.
MAX_WAITING_GAP_MINUTES = 60


# ---------------------------------------------------------------------
# 6. Paramètres de détection d'anomalies
# ---------------------------------------------------------------------

ISOLATION_FOREST_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.01,
    "random_state": 42,
    "n_jobs": -1,
}


# ---------------------------------------------------------------------
# 7. Paramètres de congestion
# ---------------------------------------------------------------------

# Le seuil de forte activité est calculé à partir des données.
# Ne pas fixer ici une valeur telle que 45 : elle doit être calculée
# à partir de la distribution observée dans les données.
HIGH_ACTIVITY_QUANTILE = 0.90


# ---------------------------------------------------------------------
# 8. Création des répertoires de sortie
# ---------------------------------------------------------------------

def ensure_output_directory() -> None:
    """Crée le répertoire de sortie s'il n'existe pas."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
