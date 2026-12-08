
import pandas as pd


def validate_ais_rules(ais: pd.DataFrame) -> pd.DataFrame:
    """
    Applique les règles métier de validation AIS.

    Reproduit la logique du Notebook 02 :
    - contrôle SOG ;
    - contrôle COG ;
    - contrôle longitude et latitude ;
    - identification des anomalies métier.
    """

    if not isinstance(ais, pd.DataFrame):
        raise TypeError("ais doit être un DataFrame pandas.")

    required_columns = [
        "sog",
        "longitude",
        "latitude",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in ais.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes nécessaires absentes : {missing_columns}"
        )

    result = ais.copy()

    # 1. Contrôle SOG
    result["rule_invalid_sog"] = (
        result["sog"].notna()
        & (result["sog"] < 0)
    )

    # 2. Contrôle COG
    if "cog" in result.columns:

        result["rule_cog_unavailable"] = (
            result["cog"].eq(360)
        )

        result["rule_invalid_cog"] = (
            (
                result["cog"].notna()
                & (result["cog"] < 0)
                & (result["cog"] != 360)
            )
            |
            (
                result["cog"].notna()
                & (result["cog"] > 360)
            )
        )

    else:
        result["rule_cog_unavailable"] = False
        result["rule_invalid_cog"] = False

    # 3. Contrôle des coordonnées géographiques
    result["rule_invalid_longitude"] = (
        result["longitude"].notna()
        & ~result["longitude"].between(-180, 180)
    )

    result["rule_invalid_latitude"] = (
        result["latitude"].notna()
        & ~result["latitude"].between(-90, 90)
    )

    # 4. Agrégation des règles métier
    rule_columns = [
        "rule_invalid_sog",
        "rule_invalid_cog",
        "rule_invalid_longitude",
        "rule_invalid_latitude",
    ]

    result["is_rule_anomaly"] = (
        result[rule_columns].any(axis=1)
    )

    return result


def compare_anomaly_methods(ais: pd.DataFrame) -> dict:
    """
    Compare les anomalies Isolation Forest et les règles métier.
    """

    required_columns = [
        "is_rule_anomaly",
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

    comparison = pd.crosstab(
        ais["is_rule_anomaly"],
        ais["is_ml_anomaly"],
        rownames=["Règles métier"],
        colnames=["Isolation Forest"],
        dropna=False,
    )

    return {
        "comparison": comparison,
        "rule_anomaly_count": int(
            ais["is_rule_anomaly"].sum()
        ),
        "ml_anomaly_count": int(
            ais["is_ml_anomaly"].sum()
        ),
    }
