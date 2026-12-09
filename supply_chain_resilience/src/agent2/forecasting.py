
"""Chargement et utilisation du modèle de prévision de l'Agent 2."""

import joblib
import numpy as np
import pandas as pd

from src.agent2.config import (
    MODEL_PATH,
    FEATURE_COLUMNS,
)


def load_model(model_path=MODEL_PATH):
    """
    Charge le modèle Random Forest sauvegardé.
    Aucun nouvel entraînement n'est effectué.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

    model = joblib.load(model_path)

    expected_features = len(FEATURE_COLUMNS)
    actual_features = getattr(model, "n_features_in_", None)

    if actual_features != expected_features:
        raise ValueError(
            f"Incompatibilité : le modèle attend "
            f"{actual_features} variables, "
            f"mais {expected_features} sont configurées."
        )

    print("Modèle chargé :", model_path.name)
    print("Type :", type(model).__name__)
    print("Variables attendues :", actual_features)

    return model


def predict(model, features):
    """
    Produit des prédictions à partir d'un DataFrame
    contenant les 21 variables attendues.
    """
    if not isinstance(features, pd.DataFrame):
        raise TypeError(
            "Les variables doivent être fournies dans un DataFrame pandas."
        )

    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Variables manquantes : {missing_columns}"
        )

    X = features[FEATURE_COLUMNS].copy()

    predictions = model.predict(X)
    predictions = np.asarray(predictions, dtype=float)

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Les prédictions contiennent des valeurs non finies."
        )

    if (predictions < 0).any():
        raise ValueError(
            "Le modèle a produit des prédictions négatives."
        )

    return predictions


def get_forecast_summary(forecasts):
    """
    Calcule un résumé des prévisions déjà générées.
    """
    required = {"date", "predicted_sales"}

    if not required.issubset(forecasts.columns):
        raise ValueError(
            f"Colonnes requises : {sorted(required)}"
        )

    summary = (
        forecasts.groupby("date", as_index=False)
        ["predicted_sales"]
        .sum()
        .rename(
            columns={
                "predicted_sales": "total_predicted_sales"
            }
        )
    )

    summary["date"] = pd.to_datetime(summary["date"])

    return summary
