
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from src.agent1.config import ISOLATION_FOREST_PARAMS


FEATURE_CANDIDATES = [
    "sog",
    "cog",
    "heading",
    "longitude",
    "latitude",
    "vessel_length",
    "width",
    "draft",
]

MISSING_INDICATOR_FEATURES = [
    "sog",
    "draft",
    "cog_sin",
    "heading_sin",
]


def prepare_anomaly_features(ais: pd.DataFrame) -> pd.DataFrame:
    """
    Prépare les variables numériques utilisées par Isolation Forest.

    Reproduit la préparation du Notebook 02 :
    - sélection des variables disponibles ;
    - remplacement des valeurs infinies ;
    - suppression des colonnes entièrement manquantes ;
    - transformation circulaire de COG et heading ;
    - création des indicateurs de valeurs manquantes ;
    - imputation par la médiane.
    """
    if not isinstance(ais, pd.DataFrame):
        raise TypeError("ais doit être un pandas DataFrame.")

    if ais.empty:
        raise ValueError("Le DataFrame AIS est vide.")

    available_features = [
        col for col in FEATURE_CANDIDATES
        if col in ais.columns
    ]

    if not available_features:
        raise ValueError(
            "Aucune variable disponible pour la détection des anomalies."
        )

    anomaly_data = ais[available_features].copy()

    # Remplacer les valeurs infinies par NaN.
    anomaly_data = anomaly_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Supprimer les variables entièrement manquantes.
    anomaly_data = anomaly_data.dropna(
        axis=1,
        how="all"
    )

    if anomaly_data.shape[1] == 0:
        raise ValueError(
            "Toutes les variables candidates sont entièrement manquantes."
        )

    # Transformation circulaire de COG et heading.
    for col in ["cog", "heading"]:
        if col in anomaly_data.columns:
            angle_rad = np.deg2rad(anomaly_data[col])

            anomaly_data[f"{col}_sin"] = np.sin(angle_rad)
            anomaly_data[f"{col}_cos"] = np.cos(angle_rad)

            anomaly_data = anomaly_data.drop(columns=[col])

    # Créer les indicateurs avant l'imputation.
    missing_indicators = pd.DataFrame(
        index=anomaly_data.index
    )

    for col in MISSING_INDICATOR_FEATURES:
        if col in anomaly_data.columns:
            missing_indicators[f"missing_{col}"] = (
                anomaly_data[col].isna().astype(int)
            )

    # Imputation des variables numériques par la médiane.
    imputer = SimpleImputer(strategy="median")

    anomaly_array = imputer.fit_transform(anomaly_data)

    anomaly_data = pd.DataFrame(
        anomaly_array,
        columns=anomaly_data.columns,
        index=ais.index
    )

    # Ajouter les indicateurs de valeurs manquantes.
    anomaly_data = pd.concat(
        [anomaly_data, missing_indicators],
        axis=1
    )

    if anomaly_data.isna().sum().sum() != 0:
        raise ValueError(
            "Des valeurs manquantes subsistent après l'imputation."
        )

    if not np.isfinite(anomaly_data.to_numpy()).all():
        raise ValueError(
            "Des valeurs infinies subsistent dans la matrice finale."
        )

    return anomaly_data


def detect_anomalies(
    ais: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, IsolationForest]:
    """
    Entraîne Isolation Forest et ajoute les résultats au DataFrame AIS.

    Retourne :
    - le DataFrame AIS enrichi ;
    - la matrice des variables utilisées ;
    - le modèle Isolation Forest entraîné.
    """
    if not isinstance(ais, pd.DataFrame):
        raise TypeError("ais doit être un pandas DataFrame.")

    anomaly_data = prepare_anomaly_features(ais)

    if len(anomaly_data) < 20 or anomaly_data.shape[1] == 0:
        raise ValueError(
            "Données insuffisantes pour entraîner Isolation Forest."
        )

    model = IsolationForest(
        n_estimators=ISOLATION_FOREST_PARAMS["n_estimators"],
        contamination=ISOLATION_FOREST_PARAMS["contamination"],
        random_state=ISOLATION_FOREST_PARAMS["random_state"],
        n_jobs=ISOLATION_FOREST_PARAMS["n_jobs"],
    )

    model.fit(anomaly_data)

    ais_result = ais.copy()

    # -1 = anomalie ; 1 = observation normale.
    ais_result["iforest_prediction"] = model.predict(anomaly_data)
    ais_result["iforest_score"] = model.decision_function(anomaly_data)
    ais_result["is_ml_anomaly"] = (
        ais_result["iforest_prediction"].eq(-1)
    )

    return ais_result, anomaly_data, model
