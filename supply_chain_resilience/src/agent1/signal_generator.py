
from datetime import datetime, timezone
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.agent1.config import (
    AGENT_ID,
    SCHEMA_VERSION,
    OUTPUT_DIR,
    WAITING_SEQUENCES_FILE,
    ANOMALIES_FILE,
    CONGESTION_HOURLY_FILE,
    MARITIME_RISK_INDICATORS_FILE,
    CLEANED_AIS_FILE,
)


# =========================================================
# 1. FONCTIONS UTILITAIRES
# =========================================================

def find_col(df, candidates):
    """Retourne la première colonne candidate présente, sans tenir compte de la casse."""
    lookup = {str(col).strip().lower(): col for col in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def parse_datetime_column(df, candidates):
    col = find_col(df, candidates)

    if col is None:
        return None, pd.Series(
            pd.NaT,
            index=df.index,
            dtype="datetime64[ns, UTC]"
        )

    parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
    return col, parsed


def numeric_series(df, candidates):
    col = find_col(df, candidates)

    if col is None:
        return None, pd.Series(np.nan, index=df.index, dtype=float)

    return col, pd.to_numeric(df[col], errors="coerce")


def json_safe(value):
    """Convertit récursivement les valeurs Pandas/NumPy en valeurs JSON standards."""

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, (pd.Timestamp, datetime)):
        if pd.isna(value):
            return None

        dt = value.to_pydatetime() if isinstance(value, pd.Timestamp) else value

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

    if isinstance(value, np.datetime64):
        return json_safe(pd.Timestamp(value))

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if isinstance(value, float):
        return value if np.isfinite(value) else None

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


def get_value(row, col, stringify=False):
    if col is None:
        return None

    value = row[col]

    if pd.isna(value):
        return None

    if stringify:
        try:
            numeric = float(value)
            if numeric.is_integer():
                return str(int(numeric))
        except (TypeError, ValueError, OverflowError):
            pass

        return str(value)

    return json_safe(value)


def _duration_unit(column_name):
    if column_name is None:
        return None

    name = str(column_name).lower()

    if "hour" in name:
        return "hours"

    if "minute" in name or "min" in name:
        return "minutes"

    return "unknown"


# =========================================================
# 2. SCORE HEURISTIQUE DE QUALITÉ
# =========================================================

def waiting_quality_scores(df):

    if df.empty:
        return pd.DataFrame(index=df.index)

    components = {}

    c_mmsi = find_col(df, ["mmsi", "vessel_mmsi"])

    _, s_start = parse_datetime_column(
        df,
        [
            "start_time", "start_datetime", "start_date_time",
            "base_date_time_start", "start"
        ]
    )

    _, s_end = parse_datetime_column(
        df,
        [
            "end_time", "end_datetime", "end_date_time",
            "base_date_time_end", "end"
        ]
    )

    c_dur, s_dur = numeric_series(
        df,
        [
            "estimated_duration_minutes",
            "observed_span_minutes",
            "duration_minutes",
            "waiting_duration_minutes",
            "duration_min",
            "duration_hours",
            "waiting_duration_hours",
            "duration",
            "estimated_duration"
        ]
    )

    c_msg, s_msg = numeric_series(
        df,
        [
            "number_of_messages",
            "message_count",
            "num_messages",
            "n_messages",
            "ais_messages",
            "messages_count"
        ]
    )

    c_cat = find_col(
        df,
        [
            "waiting_category",
            "waiting_type",
            "category",
            "navigation_status",
            "status"
        ]
    )

    components["MMSI présent"] = (
        df[c_mmsi].notna().astype(float)
        if c_mmsi else pd.Series(0.0, index=df.index)
    )

    components["Dates valides"] = (
        s_start.notna()
        & s_end.notna()
        & (s_end >= s_start)
    ).astype(float)

    components["Durée positive"] = (
        (s_dur.notna() & (s_dur > 0)).astype(float)
        if c_dur else pd.Series(0.0, index=df.index)
    )

    components["Messages renseignés"] = (
        (s_msg.notna() & (s_msg > 0)).astype(float)
        if c_msg else pd.Series(0.0, index=df.index)
    )

    components["Catégorie renseignée"] = (
        df[c_cat].notna().astype(float)
        if c_cat else pd.Series(0.0, index=df.index)
    )

    weights = {
        "MMSI présent": 0.20,
        "Dates valides": 0.25,
        "Durée positive": 0.20,
        "Messages renseignés": 0.15,
        "Catégorie renseignée": 0.20
    }

    score = sum(
        components[key] * weight
        for key, weight in weights.items()
    ) * 100

    result = pd.DataFrame(components)
    result["quality_score"] = score

    result["quality_level"] = pd.cut(
        score,
        bins=[-0.01, 59.99, 79.99, 100],
        labels=["Low", "Medium", "High"]
    ).astype("string")

    return result


# =========================================================
# 3. VALIDATION DES SÉQUENCES D'ATTENTE
# =========================================================

def validate_waiting_sequences(waiting):

    wait_invalid_mask = pd.Series(False, index=waiting.index)
    wait_review_mask = pd.Series(False, index=waiting.index)

    if waiting.empty:
        return {
            "checks": [],
            "invalid_mask": wait_invalid_mask,
            "review_mask": wait_review_mask
        }

    mmsi_col = find_col(waiting, ["mmsi", "MMSI", "vessel_mmsi"])

    seq_col = find_col(
        waiting,
        ["sequence_id", "waiting_sequence_id", "seq_id", "id"]
    )

    _, starts = parse_datetime_column(
        waiting,
        [
            "start_time", "start_datetime", "start_date_time",
            "base_date_time_start", "start"
        ]
    )

    _, ends = parse_datetime_column(
        waiting,
        [
            "end_time", "end_datetime", "end_date_time",
            "base_date_time_end", "end"
        ]
    )

    duration_col, durations = numeric_series(
        waiting,
        [
            "estimated_duration_minutes",
            "duration_minutes",
            "waiting_duration_minutes",
            "duration_min",
            "duration_hours",
            "waiting_duration_hours",
            "duration",
            "estimated_duration"
        ]
    )

    messages_col, messages = numeric_series(
        waiting,
        [
            "number_of_messages",
            "message_count",
            "num_messages",
            "n_messages",
            "ais_messages",
            "messages_count"
        ]
    )

    category_col = find_col(
        waiting,
        [
            "waiting_category", "waiting_type",
            "category", "navigation_status", "status"
        ]
    )

    missing_mmsi = (
        int(waiting[mmsi_col].isna().sum())
        if mmsi_col else len(waiting)
    )

    missing_seq = (
        int(waiting[seq_col].isna().sum())
        if seq_col else len(waiting)
    )

    invalid_dates = int((starts.isna() | ends.isna()).sum())

    reversed_dates = int(
        ((ends < starts) & starts.notna() & ends.notna()).sum()
    )

    invalid_duration = (
        int((durations <= 0).sum())
        if duration_col else 0
    )

    missing_duration = (
        int(durations.isna().sum())
        if duration_col else len(waiting)
    )

    invalid_messages = (
        int(((messages <= 0) | messages.isna()).sum())
        if messages_col else len(waiting)
    )

    missing_category = (
        int(waiting[category_col].isna().sum())
        if category_col else len(waiting)
    )

    duplicate_rows = int(waiting.duplicated().sum())

    duplicate_ids = (
        int(waiting[seq_col].duplicated().sum())
        if seq_col else 0
    )

    wait_invalid_mask |= starts.isna() | ends.isna()

    wait_invalid_mask |= (
        (ends < starts) & starts.notna() & ends.notna()
    )

    if duration_col:
        wait_invalid_mask |= durations <= 0

    if messages_col:
        wait_invalid_mask |= messages <= 0

    wait_review_mask |= wait_invalid_mask

    if duration_col:
        wait_review_mask |= durations.isna()

    if mmsi_col:
        wait_review_mask |= waiting[mmsi_col].isna()

    if seq_col:
        wait_review_mask |= (
            waiting[seq_col].isna()
            | waiting[seq_col].duplicated(keep=False)
        )

    if category_col:
        wait_review_mask |= waiting[category_col].isna()

    if messages_col:
        wait_review_mask |= messages.isna()

    total = len(waiting)

    def row(check, count, severity, note):
        return {
            "contrôle": check,
            "éléments concernés": int(count),
            "total": int(total),
            "sévérité": severity,
            "interprétation": note
        }

    checks = [
        row(
            "MMSI manquant", missing_mmsi, "Élevée",
            "Un identifiant MMSI est requis pour attribuer le signal à un navire."
        ),
        row(
            "Identifiant de séquence manquant", missing_seq, "Élevée",
            "Contrôle effectué si une colonne d'identifiant est disponible."
        ),
        row(
            "Dates début/fin invalides ou manquantes", invalid_dates, "Élevée",
            "Les horodatages doivent être interprétables."
        ),
        row(
            "Fin antérieure au début", reversed_dates, "Élevée",
            "Incohérence chronologique."
        ),
        row(
            "Durée nulle ou négative", invalid_duration, "Élevée",
            "Contrôle de la durée déclarée par le Notebook 02."
        ),
        row(
            "Durée manquante/non numérique", missing_duration, "Moyenne",
            "Durée non exploitable pour les analyses quantitatives."
        ),
        row(
            "Nombre de messages absent, nul ou négatif", invalid_messages, "Moyenne",
            "Vérifier la construction de la séquence."
        ),
        row(
            "Catégorie d'attente manquante", missing_category, "Moyenne",
            "La catégorie ne peut pas être attribuée."
        ),
        row(
            "Lignes dupliquées", duplicate_rows, "Moyenne",
            "Doublons exacts dans le fichier."
        ),
        row(
            "Identifiants de séquence dupliqués", duplicate_ids, "Moyenne",
            "À interpréter selon la granularité de l'identifiant."
        )
    ]

    return {
        "checks": checks,
        "invalid_mask": wait_invalid_mask,
        "review_mask": wait_review_mask
    }


# =========================================================
# 4. RÉSUMÉ DES ANOMALIES
# =========================================================

def summarize_anomalies(anomalies):

    if anomalies.empty:
        return {}

    mmsi_col = find_col(anomalies, ["mmsi", "vessel_mmsi"])

    ml_col = find_col(
        anomalies,
        ["is_ml_anomaly", "ml_anomaly", "iforest_anomaly"]
    )

    rule_col = find_col(
        anomalies,
        ["is_rule_anomaly", "rule_anomaly", "business_rule_anomaly"]
    )

    def as_bool(series):
        if pd.api.types.is_bool_dtype(series):
            return series.astype("boolean")

        return series.astype(str).str.strip().str.lower().map({
            "true": True,
            "1": True,
            "yes": True,
            "oui": True,
            "false": False,
            "0": False,
            "no": False,
            "non": False
        }).astype("boolean")

    ml = (
        as_bool(anomalies[ml_col])
        if ml_col else pd.Series(pd.NA, index=anomalies.index, dtype="boolean")
    )

    rule = (
        as_bool(anomalies[rule_col])
        if rule_col else pd.Series(pd.NA, index=anomalies.index, dtype="boolean")
    )

    return {
        "total_rows": len(anomalies),
        "vessels": (
            int(anomalies[mmsi_col].nunique(dropna=True))
            if mmsi_col else None
        ),
        "ml_detected": int(ml.eq(True).sum()) if ml_col else None,
        "rule_detected": int(rule.eq(True).sum()) if rule_col else None,
        "both_methods": (
            int((ml.eq(True) & rule.eq(True)).sum())
            if ml_col and rule_col else None
        ),
        "ml_only": (
            int((ml.eq(True) & rule.eq(False)).sum())
            if ml_col and rule_col else None
        ),
        "rule_only": (
            int((ml.eq(False) & rule.eq(True)).sum())
            if ml_col and rule_col else None
        )
    }


# =========================================================
# 5. SIGNAUX D'ATTENTE
# =========================================================

def records_from_waiting(df, quality_df):

    records = []

    if df.empty:
        return records

    cols = {
        "id": find_col(df, ["sequence_id", "waiting_sequence_id", "seq_id", "id"]),
        "mmsi": find_col(df, ["mmsi", "vessel_mmsi"]),
        "vessel_name": find_col(df, ["vessel_name", "ship_name", "name"]),
        "category": find_col(
            df,
            ["waiting_category", "waiting_type", "category", "navigation_status", "status"]
        ),
        "start": find_col(
            df,
            ["start_time", "start_datetime", "start_date_time", "base_date_time_start", "start"]
        ),
        "end": find_col(
            df,
            ["end_time", "end_datetime", "end_date_time", "base_date_time_end", "end"]
        ),
        "duration": find_col(
            df,
            [
                "estimated_duration_minutes", "observed_span_minutes",
                "duration_minutes", "waiting_duration_minutes",
                "duration_min", "duration_hours",
                "waiting_duration_hours", "duration", "estimated_duration"
            ]
        ),
        "messages": find_col(
            df,
            [
                "number_of_messages", "message_count", "num_messages",
                "n_messages", "ais_messages", "messages_count"
            ]
        ),
        "lat": find_col(df, ["latitude", "lat", "mean_latitude", "avg_latitude"]),
        "lon": find_col(
            df,
            ["longitude", "lon", "long", "mean_longitude", "avg_longitude"]
        )
    }

    for idx, row_data in df.iterrows():

        quality_score = None
        level = None

        if not quality_df.empty and idx in quality_df.index:
            quality_score = quality_df.loc[idx, "quality_score"]
            level = quality_df.loc[idx, "quality_level"]

        start_value = None
        end_value = None

        if cols["start"] is not None:
            parsed = pd.to_datetime(
                row_data[cols["start"]], errors="coerce", utc=True
            )

            if pd.notna(parsed):
                start_value = parsed.isoformat().replace("+00:00", "Z")

        if cols["end"] is not None:
            parsed = pd.to_datetime(
                row_data[cols["end"]], errors="coerce", utc=True
            )

            if pd.notna(parsed):
                end_value = parsed.isoformat().replace("+00:00", "Z")

        record = {
            "signal_id": (
                get_value(row_data, cols["id"], stringify=True)
                or f"waiting_row_{idx}"
            ),
            "mmsi": get_value(row_data, cols["mmsi"], stringify=True),
            "vessel_name": get_value(row_data, cols["vessel_name"]),
            "waiting_category": get_value(row_data, cols["category"]),
            "start_time": start_value,
            "end_time": end_value,
            "estimated_duration": get_value(row_data, cols["duration"]),
            "duration_source_unit": _duration_unit(cols["duration"]),
            "message_count": get_value(row_data, cols["messages"]),
            "latitude": get_value(row_data, cols["lat"]),
            "longitude": get_value(row_data, cols["lon"]),
            "data_quality_score": json_safe(quality_score),
            "confidence_level": json_safe(level)
        }

        records.append(json_safe(record))

    return records


# =========================================================
# 6. SIGNAUX DE CONGESTION
# =========================================================

def records_from_congestion(df):

    records = []

    if df.empty:
        return records

    mapping = {
        "timestamp": ["hour_timestamp", "hour", "timestamp", "datetime"],
        "ais_message_count": ["ais_messages", "message_count", "num_messages"],
        "distinct_vessels": ["unique_vessels", "distinct_vessels", "num_vessels"],
        "anchor_message_count": ["anchor_messages", "anchor_count"],
        "moored_message_count": ["moored_messages", "moored_count"],
        "low_speed_message_count": ["low_speed_messages"],
        "anchor_vessel_count": ["anchor_vessels"],
        "moored_vessel_count": ["moored_vessels"],
        "low_speed_vessel_count": ["low_speed_vessels"],
        "ml_anomaly_message_count": ["ml_anomaly_messages"],
        "anchor_share": ["anchor_share"],
        "moored_share": ["moored_share"],
        "low_speed_share": ["low_speed_share"],
        "waiting_proportion": ["waiting_message_share"],
        "ml_anomaly_share": ["ml_anomaly_share"],
        "vessels_24h": ["vessels_24h"],
        "waiting_share_24h": ["waiting_share_24h"],
        "low_speed_share_24h": ["low_speed_share_24h"],
        "high_activity": ["high_activity_hour"]
    }

    cols = {
        key: find_col(df, candidates)
        for key, candidates in mapping.items()
    }

    for idx, row_data in df.iterrows():

        record = {
            "signal_id": f"congestion_row_{idx}"
        }

        for key, col in cols.items():
            if col is not None:
                record[key] = get_value(row_data, col)

        records.append(json_safe(record))

    return records


# =========================================================
# 7. SIGNAUX D'ANOMALIE
# =========================================================

def records_from_anomalies(df):

    records = []

    if df.empty:
        return records

    mapping = {
        "mmsi": ["mmsi", "vessel_mmsi"],
        "timestamp": ["base_date_time", "timestamp", "datetime", "time"],
        "latitude": ["latitude", "lat"],
        "longitude": ["longitude", "lon", "long"],
        "speed_over_ground": ["sog", "speed_over_ground", "speed"],
        "iforest_score": ["iforest_score", "isolation_forest_score"],
        "is_ml_anomaly": ["is_ml_anomaly", "ml_anomaly"],
        "is_rule_anomaly": ["is_rule_anomaly", "rule_anomaly"],
        "navigation_status": [
            "navigation_status",
            "navigation_status_normalized",
            "nav_status",
            "status"
        ],
        "detection_method": ["detection_method", "method", "anomaly_method"]
    }

    cols = {
        key: find_col(df, candidates)
        for key, candidates in mapping.items()
    }

    for idx, row_data in df.iterrows():

        record = {
            "signal_id": f"anomaly_row_{idx}"
        }

        for key, col in cols.items():

            if col is not None:
                record[key] = get_value(
                    row_data,
                    col,
                    stringify=(key == "mmsi")
                )

        methods = []

        if str(record.get("is_ml_anomaly")).lower() in ["true", "1"]:
            methods.append("Isolation Forest")

        if str(record.get("is_rule_anomaly")).lower() in ["true", "1"]:
            methods.append("business_rules")

        if methods:
            record["detection_methods"] = methods

        records.append(json_safe(record))

    return records


# =========================================================
# 8. PÉRIODE ET ZONE GÉOGRAPHIQUE
# =========================================================

def get_period(dfs, candidate_lists):

    values = []

    for df in dfs:

        if df.empty:
            continue

        _, parsed = parse_datetime_column(df, candidate_lists)

        if parsed.notna().any():
            values.extend([parsed.min(), parsed.max()])

    if not values:
        return None, None

    return json_safe(min(values)), json_safe(max(values))


def get_geographic_area(cleaned_ais):

    if cleaned_ais.empty:
        return None

    lat_col = find_col(cleaned_ais, ["latitude", "lat"])
    lon_col = find_col(cleaned_ais, ["longitude", "lon", "long"])

    if lat_col is None or lon_col is None:
        return None

    latitudes = pd.to_numeric(
        cleaned_ais[lat_col], errors="coerce"
    ).dropna()

    longitudes = pd.to_numeric(
        cleaned_ais[lon_col], errors="coerce"
    ).dropna()

    if latitudes.empty or longitudes.empty:
        return None

    return {
        "latitude_range": [
            float(latitudes.min()),
            float(latitudes.max())
        ],
        "longitude_range": [
            float(longitudes.min()),
            float(longitudes.max())
        ],
        "description": (
            "Emprise calculée depuis les coordonnées AIS ; "
            "non assimilée à une zone portuaire nommée."
        )
    }


# =========================================================
# 9. CONTRAT JSON
# =========================================================

DEFAULT_LIMITATIONS = [
    "La couverture AIS peut être incomplète, irrégulière ou affectée par des pertes de transmission.",
    "Les statuts de navigation déclarés peuvent être absents, retardés ou erronés.",
    "Une anomalie statistique n'est pas nécessairement une perturbation maritime réelle.",
    "Les seuils de durée appliqués ici filtrent les séquences existantes ; ils ne reconstruisent pas les séquences.",
    "Les durées peuvent inclure une estimation du dernier intervalle AIS selon la méthode du Notebook 02.",
    "Sans ETA officielle et heure réelle d'arrivée, aucun retard officiel ne peut être confirmé.",
    "Les données AIS seules ne démontrent pas un retard de livraison d'un produit.",
    "Le score est un indice heuristique de qualité des données et non une probabilité de perturbation."
]


def build_agent_payload(
    waiting,
    anomalies,
    congestion,
    cleaned_ais,
    risk,
    waiting_quality=None,
    wait_review_mask=None,
    anomaly_summary=None,
    limitations=None,
    files=None
):

    waiting_quality = (
        waiting_quality
        if waiting_quality is not None
        else waiting_quality_scores(waiting)
    )

    if wait_review_mask is None:
        validation = validate_waiting_sequences(waiting)
        wait_review_mask = validation["review_mask"]

    if anomaly_summary is None:
        anomaly_summary = summarize_anomalies(anomalies)

    limitations = (
        limitations
        if limitations is not None
        else DEFAULT_LIMITATIONS
    )

    if files is None:
        files = {
            "waiting_sequences.csv": WAITING_SEQUENCES_FILE,
            "anomalies.csv": ANOMALIES_FILE,
            "congestion_hourly.csv": CONGESTION_HOURLY_FILE,
            "maritime_risk_indicators.csv": MARITIME_RISK_INDICATORS_FILE,
            "cleaned_ais.csv": CLEANED_AIS_FILE
        }

    period_start, period_end = get_period(
        [waiting, anomalies, congestion, cleaned_ais],
        [
            "base_date_time", "timestamp", "datetime",
            "start_time", "hour_timestamp"
        ]
    )

    quality_levels = (
        {
            str(key): int(value)
            for key, value in waiting_quality["quality_level"]
            .value_counts().items()
        }
        if not waiting_quality.empty else None
    )

    risk_records = (
        json_safe(risk.to_dict(orient="records"))
        if not risk.empty else []
    )

    metrics = {
        "waiting_sequence_count": int(len(waiting)),
        "waiting_sequences_flagged_for_review": (
            int(wait_review_mask.sum())
            if not waiting.empty else None
        ),
        "anomaly_record_count": int(len(anomalies)),
        "distinct_anomaly_vessels": anomaly_summary.get("vessels"),
        "congestion_hour_count": int(len(congestion)),
        "risk_indicator_record_count": int(len(risk)),
        "waiting_quality_levels": quality_levels
    }

    agent_payload = {
        "schema_version": SCHEMA_VERSION,
        "agent_id": AGENT_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace(
            "+00:00", "Z"
        ),
        "source": {
            "dataset": "AIS",
            "geographic_area": get_geographic_area(cleaned_ais),
            "period_start": period_start,
            "period_end": period_end,
            "input_files": {
                name: {
                    "path": str(path),
                    "available": Path(path).is_file()
                }
                for name, path in files.items()
            }
        },
        "metrics": metrics,
        "waiting_signals": records_from_waiting(
            waiting,
            waiting_quality
        ),
        "congestion_signals": records_from_congestion(congestion),
        "anomaly_signals": records_from_anomalies(anomalies),
        "risk_indicators": risk_records,
        "limitations": limitations,
        "integration_guidance": {
            "interpretation": (
                "Les signaux sont des observations/estimations AIS "
                "et non des retards officiels."
            ),
            "confidence_semantics": (
                "High/Medium/Low décrit la qualité heuristique des données, "
                "pas la probabilité d'une perturbation."
            ),
            "consumer_action": (
                "Les agents consommateurs doivent vérifier les champs nulls, "
                "l'horodatage UTC et schema_version avant usage."
            ),
            "schema_version_policy": (
                "Incrémenter la version lors de toute modification "
                "incompatible de structure."
            )
        }
    }

    return json_safe(agent_payload)


# =========================================================
# 10. ÉCRITURE JSON
# =========================================================

def write_agent_payload(payload, output_path=None):

    if output_path is None:
        output_path = OUTPUT_DIR / "agent1_signals.json"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    return output_path
