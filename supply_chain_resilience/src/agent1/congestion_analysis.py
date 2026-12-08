
import pandas as pd

from src.agent1.waiting_analysis import LOW_SPEED_KNOTS


def analyze_congestion(ais: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule les indicateurs horaires de congestion maritime.

    Reproduit la méthode du Notebook 02 :
    - agrégation horaire ;
    - proportions de messages ;
    - moyennes glissantes sur 24 heures ;
    - seuil de forte activité au 90e percentile.

    Returns
    -------
    pd.DataFrame
        Tableau des indicateurs horaires de congestion.
    """

    if not isinstance(ais, pd.DataFrame):
        raise TypeError("ais doit être un DataFrame pandas.")

    required_columns = [
        "mmsi",
        "base_date_time",
        "sog",
        "is_at_anchor",
        "is_moored",
        "is_ml_anomaly",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in ais.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes nécessaires absentes : {missing_columns}"
        )

    if ais.empty:
        raise ValueError(
            "Impossible de calculer la congestion : données AIS vides."
        )

    data = ais.copy()

    data["base_date_time"] = pd.to_datetime(
        data["base_date_time"],
        utc=True,
        errors="coerce"
    )

    data = data.dropna(subset=["base_date_time"]).copy()

    if data.empty:
        raise ValueError(
            "Aucune date AIS valide pour l'agrégation horaire."
        )

    data["mmsi"] = data["mmsi"].astype("string")

    data["sog"] = pd.to_numeric(
        data["sog"],
        errors="coerce"
    )

    # 1. Regroupement par heure
    data["hour_timestamp"] = (
        data["base_date_time"].dt.floor("h")
    )

    # 2. Indicateurs par observation
    data["is_low_speed_hourly"] = (
        data["sog"].between(
            0,
            LOW_SPEED_KNOTS,
            inclusive="both"
        )
    )

    data["is_anchor_hourly"] = (
        data["is_at_anchor"].fillna(False).astype(bool)
    )

    data["is_moored_hourly"] = (
        data["is_moored"].fillna(False).astype(bool)
    )

    # 3. MMSI conditionnels
    data["anchor_mmsi"] = data["mmsi"].where(
        data["is_anchor_hourly"]
    )

    data["moored_mmsi"] = data["mmsi"].where(
        data["is_moored_hourly"]
    )

    data["low_speed_mmsi"] = data["mmsi"].where(
        data["is_low_speed_hourly"]
    )

    # 4. Agrégation horaire
    congestion_hourly = (
        data.groupby("hour_timestamp")
        .agg(
            ais_messages=("mmsi", "size"),
            unique_vessels=("mmsi", "nunique"),

            anchor_messages=("is_anchor_hourly", "sum"),
            moored_messages=("is_moored_hourly", "sum"),
            low_speed_messages=("is_low_speed_hourly", "sum"),

            anchor_vessels=("anchor_mmsi", "nunique"),
            moored_vessels=("moored_mmsi", "nunique"),
            low_speed_vessels=("low_speed_mmsi", "nunique"),

            ml_anomaly_messages=("is_ml_anomaly", "sum"),
        )
        .reset_index()
    )

    # 5. Proportions de messages
    congestion_hourly["anchor_share"] = (
        congestion_hourly["anchor_messages"]
        / congestion_hourly["ais_messages"]
    )

    congestion_hourly["moored_share"] = (
        congestion_hourly["moored_messages"]
        / congestion_hourly["ais_messages"]
    )

    congestion_hourly["low_speed_share"] = (
        congestion_hourly["low_speed_messages"]
        / congestion_hourly["ais_messages"]
    )

    congestion_hourly["waiting_message_share"] = (
        (
            congestion_hourly["anchor_messages"]
            + congestion_hourly["moored_messages"]
        )
        / congestion_hourly["ais_messages"]
    )

    congestion_hourly["ml_anomaly_share"] = (
        congestion_hourly["ml_anomaly_messages"]
        / congestion_hourly["ais_messages"]
    )

    # 6. Tri chronologique
    congestion_hourly = (
        congestion_hourly
        .sort_values("hour_timestamp")
        .copy()
    )

    # 7. Moyennes glissantes sur 24 heures
    congestion_hourly["vessels_24h"] = (
        congestion_hourly["unique_vessels"]
        .rolling(window=24, min_periods=12)
        .mean()
    )

    congestion_hourly["waiting_share_24h"] = (
        congestion_hourly["waiting_message_share"]
        .rolling(window=24, min_periods=12)
        .mean()
    )

    congestion_hourly["low_speed_share_24h"] = (
        congestion_hourly["low_speed_share"]
        .rolling(window=24, min_periods=12)
        .mean()
    )

    # 8. Seuil de forte activité : quantile 90 %
    vessel_count_threshold = (
        congestion_hourly["unique_vessels"].quantile(0.90)
    )

    congestion_hourly["high_activity_hour"] = (
        congestion_hourly["unique_vessels"]
        >= vessel_count_threshold
    )

    # Conserver le seuil calculé dans les attributs du DataFrame
    congestion_hourly.attrs["high_activity_threshold"] = (
        float(vessel_count_threshold)
    )

    congestion_hourly.attrs["high_activity_hours"] = (
        int(congestion_hourly["high_activity_hour"].sum())
    )

    return congestion_hourly
