
"""Nettoyage et préparation des données AIS."""

import pandas as pd

from src.agent1.config import (
    STUDY_START_DATE,
    STUDY_END_DATE,
    GEO_BOUNDS,
)


STATUS_MAPPING = {
    "0": "under way using engine",
    "0.0": "under way using engine",
    "1": "at anchor",
    "1.0": "at anchor",
    "2": "not under command",
    "2.0": "not under command",
    "5": "moored",
    "5.0": "moored",
    "8": "under way sailing",
    "8.0": "under way sailing",
    "at anchor": "at anchor",
    "anchored": "at anchor",
    "at anchor (h)": "at anchor",
    "moored": "moored",
    "under way using engine": "under way using engine",
    "underway using engine": "under way using engine",
    "under way sailing": "under way sailing",
    "underway sailing": "under way sailing",
    "not under command": "not under command",
    "restricted manoeuverability": "restricted manoeuverability",
    "restricted maneuverability": "restricted manoeuverability",
    "constrained by her draught": "constrained by her draught",
    "船舶受限": "constrained by her draught",
    "making way": "making way",
    "not defined": "not defined",
    "undefined": "not defined",
    "unknown": "unknown",
}

def clean_ais_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filtre et nettoie les données AIS selon le Notebook 01."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Les données AIS doivent être un DataFrame.")

    if df.empty:
        raise ValueError("Le DataFrame AIS est vide.")

    required_columns = {
        "mmsi",
        "base_date_time",
        "longitude",
        "latitude",
        "sog",
    }

    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Colonnes AIS obligatoires absentes : {sorted(missing_columns)}"
        )

    ais = df.copy()

    # Préparation des types
    ais["mmsi"] = ais["mmsi"].astype("string")
    ais["base_date_time"] = pd.to_datetime(
        ais["base_date_time"],
        errors="coerce",
        utc=True,
    )

    # 1. Filtrage temporel : borne de fin exclusive
    start_date = pd.Timestamp(STUDY_START_DATE, tz="UTC")
    end_date = pd.Timestamp(STUDY_END_DATE, tz="UTC") + pd.Timedelta(days=1)

    period_mask = ais["base_date_time"].between(
        start_date,
        end_date,
        inclusive="left",
    )
    ais_period = ais.loc[period_mask].copy()

    # 2. Validation des coordonnées géographiques
    valid_coordinates = (
        ais_period["longitude"].between(-180, 180)
        & ais_period["latitude"].between(-90, 90)
    )
    ais_geo_valid = ais_period.loc[valid_coordinates].copy()

    # 3. Filtrage dans la zone d'étude
    inside_area = (
        ais_geo_valid["longitude"].between(
            GEO_BOUNDS["longitude_min"],
            GEO_BOUNDS["longitude_max"],
        )
        & ais_geo_valid["latitude"].between(
            GEO_BOUNDS["latitude_min"],
            GEO_BOUNDS["latitude_max"],
        )
    )

    ais_area = ais_geo_valid.loc[inside_area].copy()

    # 4. Copie du dataset après filtrage géographique
    ais_clean = ais_area.copy()

    # 5. Suppression des doublons strictement identiques
    ais_clean = ais_clean.drop_duplicates(keep="first")

    # 6. Suppression des observations sans informations essentielles
    ais_clean = ais_clean.dropna(
        subset=["mmsi", "base_date_time", "longitude", "latitude"]
    )

    # 7. Vérification des coordonnées
    valid_coordinates = (
        ais_clean["longitude"].between(-180, 180)
        & ais_clean["latitude"].between(-90, 90)
    )
    ais_clean = ais_clean.loc[valid_coordinates].copy()

    # 8. Repérage des doublons MMSI-date sans suppression
    remaining_duplicates = ais_clean.duplicated(
        subset=["mmsi", "base_date_time"],
        keep=False,
    )
    duplicate_cases = ais_clean.loc[remaining_duplicates].copy()

    # 9. Normalisation des statuts de navigation
    if "navigation_status" in ais_clean.columns:
        ais_clean["navigation_status_raw"] = ais_clean["navigation_status"]

        ais_clean["navigation_status_normalized"] = (
            ais_clean["navigation_status"]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"[_-]+", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
        )

        ais_clean["navigation_status_normalized"] = (
            ais_clean["navigation_status_normalized"]
            .replace(STATUS_MAPPING)
            .fillna("unknown")
        )

    # 10. Tri chronologique
    ais_clean = ais_clean.sort_values(
        ["mmsi", "base_date_time"]
    ).reset_index(drop=True)

    # Informations de contrôle
    ais_clean.attrs["duplicate_cases"] = duplicate_cases
    ais_clean.attrs["duplicate_group_count"] = (
        duplicate_cases.groupby(
            ["mmsi", "base_date_time"]
        ).ngroups
    )

    ais_clean.attrs["cleaning_summary"] = {
        "initial_rows": len(df),
        "period_rows": len(ais_period),
        "valid_coordinate_rows": len(ais_geo_valid),
        "geographic_rows": len(ais_area),
        "cleaned_rows": len(ais_clean),
        "removed_rows": len(ais_area) - len(ais_clean),
        "unique_mmsi": int(ais_clean["mmsi"].nunique()),
        "remaining_duplicate_groups": ais_clean.attrs[
            "duplicate_group_count"
        ],
    }

    return ais_clean
