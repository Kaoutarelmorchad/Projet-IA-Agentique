
"""Évaluation des performances de l'Agent 2."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_forecasts(y_true, y_pred):
    """
    Calcule MAE, RMSE et WAPE.

    y_true : ventes réellement observées.
    y_pred : ventes prédites par le modèle.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Les deux tableaux doivent être unidimensionnels.")

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Les valeurs réelles et prédites doivent avoir la même taille."
        )

    if len(y_true) == 0:
        raise ValueError("Aucune observation à évaluer.")

    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Les données contiennent des valeurs non finies.")

    if (y_true < 0).any() or (y_pred < 0).any():
        raise ValueError("Les ventes ne doivent pas être négatives.")

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    total_actual = np.sum(np.abs(y_true))

    wape = (
        np.sum(np.abs(y_true - y_pred)) / total_actual * 100
        if total_actual != 0
        else None
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "WAPE_percent": float(wape) if wape is not None else None,
        "observations": int(len(y_true)),
    }
