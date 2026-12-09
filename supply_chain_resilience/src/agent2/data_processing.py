
"""
Agent 2 - Prévisionniste-Demande
Chargement et validation des résultats M5 déjà générés.

Ce module ne réentraîne pas le modèle et ne recharge pas
l'intégralité des données M5.
"""

import json
import numpy as np
import pandas as pd

from pathlib import Path

from src.agent2.config import (
    FORECAST_JSON_PATH,
    FORECAST_CSV_PATH,
    PREPARED_DATA_DIR,
)


# ============================================================
# 1. CONSTANTES
# ============================================================

REQUIRED_CSV_COLUMNS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "d",
    "date",
    "predicted_sales",
    "weekday",
]

REQUIRED_JSON_KEYS = [
    "metadata",
    "summary",
    "daily_forecasts",
    "category_forecasts",
    "series_forecasts",
]


# ============================================================
# 2. CHARGEMENT DU JSON
# ============================================================

def load_forecast_json(path=FORECAST_JSON_PATH):
    """Charge le fichier JSON des prévisions."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier JSON introuvable : {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Le JSON doit contenir un objet.")

    missing_keys = [
        key for key in REQUIRED_JSON_KEYS
        if key not in data
    ]

    if missing_keys:
        raise ValueError(
            f"Sections manquantes dans le JSON : {missing_keys}"
        )

    return data


# ============================================================
# 3. CHARGEMENT DU CSV
# ============================================================

def load_forecast_csv(path=FORECAST_CSV_PATH):
    """Charge le CSV contenant les prévisions par série."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier CSV introuvable : {path}"
        )

    df = pd.read_csv(path)

    missing_columns = [
        col for col in REQUIRED_CSV_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans le CSV : {missing_columns}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    )

    df["predicted_sales"] = pd.to_numeric(
        df["predicted_sales"],
        errors="raise"
    )

    return df


# ============================================================
# 4. VALIDATION DES PRÉVISIONS
# ============================================================

def validate_forecasts(df, json_data):
    """
    Vérifie la cohérence des prévisions CSV et JSON.

    Retourne un dictionnaire de contrôles.
    """

    if df.empty:
        raise ValueError("Le CSV des prévisions est vide.")

    if df["predicted_sales"].isna().any():
        raise ValueError(
            "Des valeurs manquantes existent dans predicted_sales."
        )

    if not np.isfinite(df["predicted_sales"]).all():
        raise ValueError(
            "Des valeurs infinies existent dans les prévisions."
        )

    if (df["predicted_sales"] < 0).any():
        raise ValueError(
            "Des prévisions négatives ont été détectées."
        )

    duplicate_count = int(
        df.duplicated(subset=["id", "d"]).sum()
    )

    if duplicate_count:
        raise ValueError(
            f"{duplicate_count} doublons détectés pour (id, d)."
        )

    metadata = json_data["metadata"]
    summary = json_data["summary"]

    series_count = int(df["id"].nunique())
    forecast_count = int(len(df))
    day_count = int(df["date"].nunique())

    expected_series = int(metadata["series_count"])
    expected_forecasts = int(metadata["forecast_count"])
    expected_days = int(metadata["forecast_horizon_days"])

    if series_count != expected_series:
        raise ValueError(
            f"Nombre de séries incorrect : "
            f"{series_count} au lieu de {expected_series}."
        )

    if forecast_count != expected_forecasts:
        raise ValueError(
            f"Nombre de prévisions incorrect : "
            f"{forecast_count} au lieu de {expected_forecasts}."
        )

    if day_count != expected_days:
        raise ValueError(
            f"Horizon incorrect : {day_count} jours "
            f"au lieu de {expected_days}."
        )

    csv_total = float(df["predicted_sales"].sum())
    json_total = float(summary["total_predicted_sales"])

    if not np.isclose(
        csv_total,
        json_total,
        rtol=0,
        atol=0.02
    ):
        raise ValueError(
            f"Incohérence des totaux : CSV={csv_total:.2f}, "
            f"JSON={json_total:.2f}"
        )

    return {
        "valid": True,
        "series_count": series_count,
        "forecast_count": forecast_count,
        "day_count": day_count,
        "duplicate_count": duplicate_count,
        "csv_total": round(csv_total, 2),
        "json_total": json_total,
        "minimum_prediction": float(
            df["predicted_sales"].min()
        ),
        "maximum_prediction": float(
            df["predicted_sales"].max()
        ),
        "forecast_start": str(df["date"].min().date()),
        "forecast_end": str(df["date"].max().date()),
    }


# ============================================================
# 5. CHARGEMENT D'UN ÉCHANTILLON PARQUET
# ============================================================

def load_prepared_sample(batch_size=1000):
    """
    Lit uniquement un petit échantillon du premier fichier
    Parquet. Ne charge jamais les 59 millions de lignes.
    """

    import pyarrow.parquet as pq

    files = sorted(
        Path(PREPARED_DATA_DIR).glob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"Aucun fichier Parquet trouvé dans {PREPARED_DATA_DIR}"
        )

    parquet_file = pq.ParquetFile(files[0])

    batches = parquet_file.iter_batches(
        batch_size=batch_size
    )

    first_batch = next(batches, None)

    if first_batch is None:
        raise ValueError("Le fichier Parquet est vide.")

    return first_batch.to_pandas()


# ============================================================
# 6. FONCTION PRINCIPALE DE CHARGEMENT
# ============================================================

def load_agent2_data():
    """
    Charge et valide les sorties existantes de l'Agent 2.
    """

    print("=" * 60)
    print("CHARGEMENT DES DONNÉES - AGENT 2")
    print("=" * 60)

    json_data = load_forecast_json()
    forecast_df = load_forecast_csv()

    validation = validate_forecasts(
        forecast_df,
        json_data
    )

    print("JSON chargé :", FORECAST_JSON_PATH.name)
    print("CSV chargé :", FORECAST_CSV_PATH.name)
    print("Validation :", validation["valid"])
    print("Séries :", validation["series_count"])
    print("Prévisions :", validation["forecast_count"])
    print("Horizon :", validation["day_count"], "jours")
    print("Total prédit :", validation["csv_total"])
    print(
        "Période :",
        validation["forecast_start"],
        "->",
        validation["forecast_end"]
    )

    return {
        "json": json_data,
        "forecasts": forecast_df,
        "validation": validation,
    }
