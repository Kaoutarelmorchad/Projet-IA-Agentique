"""Chargement des données AIS pour l'Agent 1."""

import pandas as pd

from src.agent1.config import AIS_SOURCE_FILE


def load_ais_data(file_path=AIS_SOURCE_FILE) -> pd.DataFrame:
    """Charge le fichier AIS CSV et retourne un DataFrame.

    Args:
        file_path: Chemin du fichier CSV AIS.

    Returns:
        DataFrame contenant les données AIS.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.
        ValueError: Si le fichier est vide.
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier AIS introuvable : {file_path}"
        )

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"Le fichier AIS est vide : {file_path}"
        ) from exc

    if df.empty:
        raise ValueError(
            f"Aucune donnée AIS disponible dans : {file_path}"
        )

    return df