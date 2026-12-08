
import numpy as np
import pandas as pd
import pytest

from src.agent1.ais_loader import load_ais_data
from src.agent1.ais_cleaning import clean_ais_data
from src.agent1.waiting_analysis import (
    prepare_waiting_observations,
    build_waiting_sequence_ids,
    build_waiting_sequences,
    analyze_waiting_sequences,
)
from src.agent1.anomaly_detection import (
    prepare_anomaly_features,
    detect_anomalies,
)
from src.agent1.congestion_analysis import analyze_congestion
from src.agent1.delay_estimation import estimate_waiting_durations
from src.agent1.rule_validation import (
    validate_ais_rules,
    compare_anomaly_methods,
)


# ============================================================
# 1. AIS LOADER
# ============================================================

def test_load_ais_data_success(tmp_path):
    file_path = tmp_path / "ais.csv"
    pd.DataFrame({
        "mmsi": [123456789, 987654321],
        "sog": [1.2, 2.5],
    }).to_csv(file_path, index=False)

    result = load_ais_data(file_path)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert "mmsi" in result.columns


def test_load_ais_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ais_data(tmp_path / "missing.csv")


def test_load_ais_data_empty_file(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="vide"):
        load_ais_data(file_path)


# ============================================================
# 2. AIS CLEANING
# ============================================================

def make_cleaning_data():
    return pd.DataFrame({
        "mmsi": [111, 111, 222, 333, 444],
        "base_date_time": [
            "2026-06-01 10:00:00",
            "2026-06-01 10:00:00",
            "2026-06-02 10:00:00",
            "2026-07-02 10:00:00",
            "2026-06-03 10:00:00",
        ],
        "longitude": [
            -118.20, -118.20, -118.25, -118.20, 0
        ],
        "latitude": [
            33.70, 33.70, 33.75, 33.70, 0
        ],
        "sog": [0.1, 0.1, 2.0, 1.0, 1.0],
        "navigation_status": [5, 5, 1, 0, 5],
    })


def test_clean_ais_data_filters_and_normalizes():
    data = make_cleaning_data()

    result = clean_ais_data(data)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert result["mmsi"].nunique() == 2
    assert result["base_date_time"].dt.tz is not None
    assert "navigation_status_normalized" in result.columns

    statuses = set(result["navigation_status_normalized"])
    assert statuses == {"moored", "at anchor"}


def test_clean_ais_data_removes_exact_duplicates():
    data = make_cleaning_data()

    result = clean_ais_data(data)

    assert not result.duplicated().any()


def test_clean_ais_data_invalid_input():
    with pytest.raises(TypeError):
        clean_ais_data([1, 2, 3])


def test_clean_ais_data_missing_columns():
    data = pd.DataFrame({"mmsi": [123]})

    with pytest.raises(ValueError, match="obligatoires absentes"):
        clean_ais_data(data)


# ============================================================
# 3. WAITING ANALYSIS
# ============================================================

def make_waiting_data():
    return pd.DataFrame({
        "mmsi": [111, 111, 111, 222, 222],
        "base_date_time": [
            "2026-06-01 10:00:00",
            "2026-06-01 10:30:00",
            "2026-06-01 11:00:00",
            "2026-06-01 10:00:00",
            "2026-06-01 10:30:00",
        ],
        "sog": [0.1, 0.2, 0.1, 5.0, 0.1],
        "navigation_status": [
            "moored",
            "moored",
            "moored",
            "under way using engine",
            "under way using engine",
        ],
        "latitude": [33.7] * 5,
        "longitude": [-118.2] * 5,
    })


def test_prepare_waiting_observations():
    result = prepare_waiting_observations(make_waiting_data())

    assert "waiting_category" in result.columns
    assert "time_diff_minutes" in result.columns
    assert "is_moored" in result.columns
    assert "is_at_anchor" in result.columns

    assert (result["waiting_category"] == "moored").sum() == 3
    assert (result["waiting_category"] == "low_speed_other_status").sum() == 1
    assert (result["waiting_category"] == "not_waiting").sum() == 1


def test_build_waiting_sequence_ids():
    prepared = prepare_waiting_observations(make_waiting_data())

    result = build_waiting_sequence_ids(prepared)

    assert "sequence_id" in result.columns
    assert result["sequence_id"].notna().sum() == 4
    assert result.loc[
        result["mmsi"] == "111", "sequence_id"
    ].nunique() == 1


def test_build_waiting_sequences():
    prepared = prepare_waiting_observations(make_waiting_data())
    identified = build_waiting_sequence_ids(prepared)

    retained, all_sequences = build_waiting_sequences(identified)

    assert isinstance(retained, pd.DataFrame)
    assert isinstance(all_sequences, pd.DataFrame)
    assert len(all_sequences) == 2
    assert len(retained) == 1
    assert retained.iloc[0]["estimated_duration_minutes"] == 60


def test_analyze_waiting_sequences():
    processed, retained, all_sequences = analyze_waiting_sequences(
        make_waiting_data()
    )

    assert "sequence_id" in processed.columns
    assert len(retained) == 1
    assert len(all_sequences) == 2


# ============================================================
# 4. ANOMALY DETECTION
# ============================================================

def make_anomaly_data(n=40):
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "sog": rng.uniform(0, 15, n),
        "cog": rng.uniform(0, 360, n),
        "heading": rng.uniform(0, 360, n),
        "longitude": rng.uniform(-118.3, -118.1, n),
        "latitude": rng.uniform(33.6, 33.8, n),
        "vessel_length": rng.uniform(50, 300, n),
        "width": rng.uniform(10, 50, n),
        "draft": rng.uniform(2, 15, n),
    })


def test_prepare_anomaly_features():
    data = make_anomaly_data()
    data.loc[0, "sog"] = np.nan
    data.loc[1, "draft"] = np.inf

    result = prepare_anomaly_features(data)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(data)
    assert result.isna().sum().sum() == 0
    assert np.isfinite(result.to_numpy()).all()
    assert "cog_sin" in result.columns
    assert "cog_cos" in result.columns
    assert "heading_sin" in result.columns
    assert "heading_cos" in result.columns


def test_detect_anomalies():
    data = make_anomaly_data()

    result, features, model = detect_anomalies(data)

    assert len(result) == len(data)
    assert len(features) == len(data)
    assert "iforest_prediction" in result.columns
    assert "iforest_score" in result.columns
    assert "is_ml_anomaly" in result.columns
    assert result["is_ml_anomaly"].dtype == bool
    assert model is not None


def test_prepare_anomaly_features_rejects_empty_data():
    with pytest.raises(ValueError):
        prepare_anomaly_features(pd.DataFrame())


# ============================================================
# 5. CONGESTION ANALYSIS
# ============================================================

def make_congestion_data():
    timestamps = pd.date_range(
        "2026-06-01 00:00:00",
        periods=30,
        freq="h",
        tz="UTC",
    )

    return pd.DataFrame({
        "mmsi": [str(100000000 + i % 5) for i in range(30)],
        "base_date_time": timestamps,
        "sog": [0.2 if i % 2 == 0 else 5.0 for i in range(30)],
        "is_at_anchor": [i % 3 == 0 for i in range(30)],
        "is_moored": [i % 4 == 0 for i in range(30)],
        "is_ml_anomaly": [i % 10 == 0 for i in range(30)],
    })


def test_analyze_congestion():
    result = analyze_congestion(make_congestion_data())

    expected_columns = [
        "hour_timestamp",
        "ais_messages",
        "unique_vessels",
        "anchor_messages",
        "moored_messages",
        "low_speed_messages",
        "waiting_message_share",
        "high_activity_hour",
    ]

    for column in expected_columns:
        assert column in result.columns

    assert len(result) == 30
    assert result["ais_messages"].sum() == 30
    assert result["high_activity_hour"].dtype == bool
    assert "high_activity_threshold" in result.attrs


def test_analyze_congestion_missing_columns():
    with pytest.raises(ValueError, match="absentes"):
        analyze_congestion(pd.DataFrame({"mmsi": [1]}))


def test_analyze_congestion_empty_data():
    columns = [
        "mmsi",
        "base_date_time",
        "sog",
        "is_at_anchor",
        "is_moored",
        "is_ml_anomaly",
    ]

    with pytest.raises(ValueError, match="vides"):
        analyze_congestion(pd.DataFrame(columns=columns))


# ============================================================
# 6. DELAY ESTIMATION
# ============================================================

def test_estimate_waiting_durations():
    data = pd.DataFrame({
        "estimated_duration_minutes": [30, 120, 240, 480, 900]
    })

    result = estimate_waiting_durations(data)

    assert "estimated_wait_hours" in result.columns
    assert "waiting_duration_band" in result.columns

    assert result["estimated_wait_hours"].tolist() == [
        0.5, 2, 4, 8, 15
    ]

    assert result["waiting_duration_band"].notna().all()


def test_estimate_waiting_durations_empty():
    result = estimate_waiting_durations(pd.DataFrame())

    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_estimate_waiting_durations_missing_column():
    with pytest.raises(ValueError, match="manquantes"):
        estimate_waiting_durations(pd.DataFrame({"mmsi": [123]}))


# ============================================================
# 7. RULE VALIDATION
# ============================================================

def test_validate_ais_rules():
    data = pd.DataFrame({
        "sog": [5, -1, 2, 3],
        "cog": [180, 360, -5, 400],
        "longitude": [-118.2, 200, -118.1, -118.0],
        "latitude": [33.7, 33.8, 100, 33.6],
    })

    result = validate_ais_rules(data)

    assert "rule_invalid_sog" in result.columns
    assert "rule_cog_unavailable" in result.columns
    assert "rule_invalid_cog" in result.columns
    assert "rule_invalid_longitude" in result.columns
    assert "rule_invalid_latitude" in result.columns
    assert "is_rule_anomaly" in result.columns

    assert result["rule_invalid_sog"].sum() == 1
    assert result["rule_cog_unavailable"].sum() == 1
    assert result["rule_invalid_cog"].sum() == 2
    assert result["rule_invalid_longitude"].sum() == 1
    assert result["rule_invalid_latitude"].sum() == 1


def test_validate_ais_rules_without_cog():
    data = pd.DataFrame({
        "sog": [1, 2],
        "longitude": [-118.2, -118.1],
        "latitude": [33.7, 33.8],
    })

    result = validate_ais_rules(data)

    assert result["rule_cog_unavailable"].sum() == 0
    assert result["rule_invalid_cog"].sum() == 0


def test_compare_anomaly_methods():
    data = pd.DataFrame({
        "is_rule_anomaly": [False, True, False, True],
        "is_ml_anomaly": [False, False, True, True],
    })

    result = compare_anomaly_methods(data)

    assert result["rule_anomaly_count"] == 2
    assert result["ml_anomaly_count"] == 2
    assert isinstance(result["comparison"], pd.DataFrame)


def test_compare_anomaly_methods_missing_columns():
    with pytest.raises(ValueError, match="absentes"):
        compare_anomaly_methods(pd.DataFrame({"mmsi": [123]}))
