
import json

import pandas as pd

from src.agent1.signal_generator import (
    waiting_quality_scores,
    validate_waiting_sequences,
    summarize_anomalies,
    records_from_waiting,
    records_from_congestion,
    records_from_anomalies,
    build_agent_payload,
)


def test_waiting_quality_scores_returns_expected_columns():
    waiting = pd.DataFrame({
        "mmsi": ["123", "456"],
        "start_time": [
            "2026-06-01 10:00:00",
            "2026-06-01 11:00:00",
        ],
        "end_time": [
            "2026-06-01 12:00:00",
            "2026-06-01 13:00:00",
        ],
        "estimated_duration_minutes": [120, 120],
        "number_of_messages": [10, 15],
        "waiting_category": ["moored", "at_anchor"],
    })

    result = waiting_quality_scores(waiting)

    assert len(result) == 2
    assert "quality_score" in result.columns
    assert "quality_level" in result.columns
    assert result["quality_score"].between(0, 100).all()


def test_validate_waiting_sequences_returns_expected_structure():
    waiting = pd.DataFrame({
        "mmsi": ["123", "456"],
        "sequence_id": [1, 2],
        "start_time": [
            "2026-06-01 10:00:00",
            "2026-06-01 11:00:00",
        ],
        "end_time": [
            "2026-06-01 12:00:00",
            "2026-06-01 13:00:00",
        ],
        "estimated_duration_minutes": [120, 120],
        "number_of_messages": [10, 15],
        "waiting_category": ["moored", "at_anchor"],
    })

    result = validate_waiting_sequences(waiting)

    assert isinstance(result, dict)
    assert "checks" in result
    assert "invalid_mask" in result
    assert "review_mask" in result
    assert len(result["checks"]) == 10
    assert not result["invalid_mask"].any()
    assert not result["review_mask"].any()


def test_summarize_anomalies():
    anomalies = pd.DataFrame({
        "mmsi": ["123", "456"],
        "is_ml_anomaly": [True, True],
        "is_rule_anomaly": [False, False],
    })

    result = summarize_anomalies(anomalies)

    assert result["total_rows"] == 2
    assert result["vessels"] == 2
    assert result["ml_detected"] == 2
    assert result["rule_detected"] == 0
    assert result["ml_only"] == 2


def test_records_from_waiting():
    waiting = pd.DataFrame({
        "mmsi": ["123"],
        "sequence_id": [1],
        "start_time": ["2026-06-01 10:00:00"],
        "end_time": ["2026-06-01 12:00:00"],
        "estimated_duration_minutes": [120],
        "number_of_messages": [10],
        "waiting_category": ["moored"],
    })

    quality = waiting_quality_scores(waiting)

    result = records_from_waiting(waiting, quality)

    assert len(result) == 1
    assert result[0]["duration_source_unit"] == "minutes"
    assert result[0]["mmsi"] == "123"


def test_records_from_congestion():
    congestion = pd.DataFrame({
        "hour_timestamp": ["2026-06-01 10:00:00"],
        "ais_messages": [100],
        "unique_vessels": [20],
        "anchor_messages": [30],
        "moored_messages": [40],
        "low_speed_messages": [10],
    })

    result = records_from_congestion(congestion)

    assert len(result) == 1
    assert result[0]["ais_message_count"] == 100
    assert result[0]["distinct_vessels"] == 20


def test_records_from_anomalies():
    anomalies = pd.DataFrame({
        "mmsi": ["123"],
        "base_date_time": ["2026-06-01 10:00:00"],
        "longitude": [-118.2],
        "latitude": [33.7],
        "sog": [0.5],
        "iforest_score": [-0.2],
        "is_ml_anomaly": [True],
        "is_rule_anomaly": [False],
        "status": ["moored"],
    })

    result = records_from_anomalies(anomalies)

    assert len(result) == 1
    assert result[0]["mmsi"] == "123"
    assert result[0]["navigation_status"] == "moored"


def test_build_agent_payload_structure():
    waiting = pd.DataFrame({
        "mmsi": ["123"],
        "sequence_id": [1],
        "start_time": ["2026-06-01 10:00:00"],
        "end_time": ["2026-06-01 12:00:00"],
        "estimated_duration_minutes": [120],
        "number_of_messages": [10],
        "waiting_category": ["moored"],
    })

    anomalies = pd.DataFrame({
        "mmsi": ["123"],
        "base_date_time": ["2026-06-01 10:00:00"],
        "longitude": [-118.2],
        "latitude": [33.7],
        "sog": [0.5],
        "iforest_score": [-0.2],
        "is_ml_anomaly": [True],
        "is_rule_anomaly": [False],
        "status": ["moored"],
    })

    congestion = pd.DataFrame({
        "hour_timestamp": ["2026-06-01 10:00:00"],
        "ais_messages": [100],
        "unique_vessels": [20],
        "anchor_messages": [30],
        "moored_messages": [40],
        "low_speed_messages": [10],
    })

    cleaned_ais = pd.DataFrame({
        "base_date_time": ["2026-06-01 10:00:00"],
        "latitude": [33.7],
        "longitude": [-118.2],
    })

    risk = pd.DataFrame({
        "indicator": ["test_indicator"],
        "value": [1],
        "unit": ["count"],
        "interpretation": ["Test"],
    })

    quality = waiting_quality_scores(waiting)

    payload = build_agent_payload(
        waiting=waiting,
        anomalies=anomalies,
        congestion=congestion,
        cleaned_ais=cleaned_ais,
        risk=risk,
        waiting_quality=quality,
    )

    expected_keys = {
        "schema_version",
        "agent_id",
        "generated_at_utc",
        "source",
        "metrics",
        "waiting_signals",
        "congestion_signals",
        "anomaly_signals",
        "risk_indicators",
        "limitations",
        "integration_guidance",
    }

    assert set(payload.keys()) == expected_keys
    assert len(payload["waiting_signals"]) == 1
    assert len(payload["congestion_signals"]) == 1
    assert len(payload["anomaly_signals"]) == 1
    assert len(payload["risk_indicators"]) == 1


def test_payload_is_json_serializable():
    waiting = pd.DataFrame()
    anomalies = pd.DataFrame()
    congestion = pd.DataFrame()
    cleaned_ais = pd.DataFrame()
    risk = pd.DataFrame()

    payload = build_agent_payload(
        waiting=waiting,
        anomalies=anomalies,
        congestion=congestion,
        cleaned_ais=cleaned_ais,
        risk=risk,
    )

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
    )

    assert isinstance(serialized, str)
