
import numpy as np
import pandas as pd


def estimate_waiting_durations(waiting_sequences: pd.DataFrame) -> pd.DataFrame:
    """
    Convertit les durées estimées d'attente en heures
    et ajoute une catégorie descriptive de durée.

    Attention : il s'agit de durées d'attente observées,
    pas de retards logistiques ou contractuels.
    """
    if not isinstance(waiting_sequences, pd.DataFrame):
        raise TypeError("waiting_sequences doit être un DataFrame pandas.")

    result = waiting_sequences.copy()

    if result.empty:
        return result

    required_columns = ["estimated_duration_minutes"]
    missing_columns = [
        col for col in required_columns if col not in result.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes obligatoires manquantes : {missing_columns}"
        )

    result["estimated_wait_hours"] = (
        result["estimated_duration_minutes"] / 60
    )

    result["waiting_duration_band"] = pd.cut(
        result["estimated_wait_hours"],
        bins=[-0.001, 1, 3, 6, 12, np.inf],
        labels=["≤1h", "1–3h", "3–6h", "6–12h", ">12h"]
    )

    return result
