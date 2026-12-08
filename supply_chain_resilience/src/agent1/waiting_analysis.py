
"""Analyse des séquences d'attente des navires AIS."""

import numpy as np
import pandas as pd

from src.agent1.config import (
    MAX_WAITING_GAP_MINUTES,
    MIN_WAITING_DURATION_MINUTES,
)


LOW_SPEED_KNOTS = 0.5

WAITING_CATEGORIES = {
    "at_anchor",
    "moored",
    "low_speed_other_status",
}


def prepare_waiting_observations(df: pd.DataFrame) -> pd.DataFrame:
    """Classe les observations AIS selon leur statut et leur vitesse."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Les données AIS doivent être un DataFrame.")

    if df.empty:
        raise ValueError("Le DataFrame AIS est vide.")

    required_columns = {
        "mmsi",
        "base_date_time",
        "sog",
    }

    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(
            f"Colonnes obligatoires absentes : {sorted(missing)}"
        )

    ais = df.copy()

    ais["mmsi"] = ais["mmsi"].astype("string")
    ais["base_date_time"] = pd.to_datetime(
        ais["base_date_time"],
        errors="coerce",
        utc=True,
    )
    ais["sog"] = pd.to_numeric(ais["sog"], errors="coerce")

    # Priorité aux statuts déjà normalisés.
    if "navigation_status_label" in ais.columns:
        status_source = "navigation_status_label"
    elif "navigation_status_normalized" in ais.columns:
        status_source = "navigation_status_normalized"
    elif "navigation_status" in ais.columns:
        status_source = "navigation_status"
    else:
        status_source = None

    if status_source is not None:
        ais["status"] = (
            ais[status_source]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"[_-]+", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .fillna("unknown")
        )
    else:
        ais["status"] = "unknown"

    # Identification des observations à faible vitesse.
    ais["low_speed"] = ais["sog"].between(
        0,
        LOW_SPEED_KNOTS,
        inclusive="both",
    )

    # Identification des navires à l'ancre et amarrés.
    ais["is_at_anchor"] = ais["status"].str.contains(
        r"at anchor|anchored",
        regex=True,
        na=False,
    )

    ais["is_moored"] = ais["status"].str.fullmatch(
        r"moored",
        na=False,
    )

    # Classification : priorité à l'ancre, puis à quai, puis faible vitesse.
    ais["waiting_category"] = np.select(
        [
            ais["is_at_anchor"],
            ais["is_moored"],
            ais["low_speed"],
        ],
        [
            "at_anchor",
            "moored",
            "low_speed_other_status",
        ],
        default="not_waiting",
    )

    ais = ais.sort_values(
        ["mmsi", "base_date_time"]
    ).copy()

    # Écart temporel entre deux observations consécutives du même navire.
    ais["time_diff_minutes"] = (
        ais.groupby("mmsi")["base_date_time"]
        .diff()
        .dt.total_seconds()
        .div(60)
    )

    ais.attrs["status_source"] = status_source

    return ais


def build_waiting_sequence_ids(ais: pd.DataFrame) -> pd.DataFrame:
    """Construit les identifiants de séquences d'attente par navire."""

    if "waiting_category" not in ais.columns:
        raise ValueError("La colonne waiting_category est absente.")

    if "time_diff_minutes" not in ais.columns:
        raise ValueError("La colonne time_diff_minutes est absente.")

    ais = ais.sort_values(
        ["mmsi", "base_date_time"]
    ).copy()

    ais["is_waiting_observation"] = (
        ais["waiting_category"].isin(WAITING_CATEGORIES)
    )

    previous_category = (
        ais.groupby("mmsi")["waiting_category"].shift()
    )

    previous_waiting = (
        ais["is_waiting_observation"]
        .groupby(ais["mmsi"])
        .shift(fill_value=False)
    )

    new_sequence = (
        ais["is_waiting_observation"]
        & (
            ~previous_waiting
            | ais["waiting_category"].ne(previous_category)
            | ais["time_diff_minutes"].gt(MAX_WAITING_GAP_MINUTES)
            | ais["time_diff_minutes"].isna()
        )
    )

    ais["sequence_start_flag"] = new_sequence

    ais["sequence_group"] = (
        ais.groupby("mmsi")["sequence_start_flag"].cumsum()
    )

    ais.loc[
        ~ais["is_waiting_observation"],
        "sequence_group",
    ] = np.nan

    sequence_numbers = (
        ais["sequence_group"]
        .astype("Int64")
        .astype("string")
    )

    ais["sequence_id"] = pd.Series(
        pd.NA,
        index=ais.index,
        dtype="string",
    )

    waiting_mask = ais["is_waiting_observation"]

    ais.loc[waiting_mask, "sequence_id"] = (
        ais.loc[waiting_mask, "mmsi"]
        + "_"
        + sequence_numbers.loc[waiting_mask]
    )

    return ais


def aggregate_waiting_sequence(
    group: pd.DataFrame,
    sequence_id: str,
) -> dict:
    """Calcule les indicateurs d'une séquence d'attente."""

    group = group.sort_values("base_date_time")

    first_time = group["base_date_time"].iloc[0]
    last_time = group["base_date_time"].iloc[-1]

    observed_span = (
        last_time - first_time
    ).total_seconds() / 60

    internal_gaps = group["time_diff_minutes"].iloc[1:]

    max_internal_gap = (
        internal_gaps.max()
        if not internal_gaps.empty
        else np.nan
    )

    category_mode = group["waiting_category"].mode()

    result = {
        "mmsi": group["mmsi"].iloc[0],
        "sequence_id": sequence_id,
        "waiting_category": (
            category_mode.iloc[0]
            if not category_mode.empty
            else "unknown"
        ),
        "start_time": first_time,
        "end_time": last_time,
        "observed_span_minutes": observed_span,
        "estimated_duration_minutes": observed_span,
        "number_of_messages": len(group),
        "mean_sog_knots": group["sog"].mean(),
        "max_sog_knots": group["sog"].max(),
        "mean_latitude": (
            group["latitude"].mean()
            if "latitude" in group.columns
            else np.nan
        ),
        "mean_longitude": (
            group["longitude"].mean()
            if "longitude" in group.columns
            else np.nan
        ),
        "max_gap_minutes": max_internal_gap,
    }

    for optional_col in [
        "vessel_name",
        "vessel_type",
        "vessel_length",
        "draft",
    ]:
        if optional_col in group.columns:
            result[optional_col] = (
                group[optional_col].dropna().iloc[0]
                if group[optional_col].notna().any()
                else np.nan
            )

    return result


def build_waiting_sequences(
    ais: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agrège les séquences et applique le seuil de durée minimale.

    Returns:
        waiting_sequences:
            Séquences retenues selon le seuil de 30 minutes.

        waiting_sequences_all:
            Toutes les séquences agrégées, avec leur indicateur retained.
    """

    if "is_waiting_observation" not in ais.columns:
        raise ValueError(
            "Exécuter build_waiting_sequence_ids() avant l'agrégation."
        )

    waiting_rows = ais.loc[
        ais["is_waiting_observation"]
        & ais["sequence_id"].notna()
    ].copy()

    if waiting_rows.empty:
        empty = pd.DataFrame()
        return empty.copy(), empty.copy()

    aggregated_results = []

    for sequence_id, group in waiting_rows.groupby(
        "sequence_id",
        sort=False,
    ):
        aggregated_results.append(
            aggregate_waiting_sequence(group, sequence_id)
        )

    waiting_sequences_all = pd.DataFrame(aggregated_results)

    waiting_sequences_all["retained"] = (
        waiting_sequences_all["estimated_duration_minutes"]
        >= MIN_WAITING_DURATION_MINUTES
    )

    waiting_sequences = waiting_sequences_all.loc[
        waiting_sequences_all["retained"]
    ].copy()

    return (
        waiting_sequences.reset_index(drop=True),
        waiting_sequences_all.reset_index(drop=True),
    )


def analyze_waiting_sequences(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Exécute toute l'analyse des séquences d'attente.

    Returns:
        ais_processed, waiting_sequences, waiting_sequences_all
    """

    ais_processed = prepare_waiting_observations(df)

    ais_processed = build_waiting_sequence_ids(
        ais_processed
    )

    waiting_sequences, waiting_sequences_all = (
        build_waiting_sequences(ais_processed)
    )

    return (
        ais_processed,
        waiting_sequences,
        waiting_sequences_all,
    )
