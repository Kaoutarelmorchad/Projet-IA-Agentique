
import json

import pandas as pd
import pytest

from src.agent1 import agent as agent_module


def create_csv(path, data):
    """Create a small CSV file for testing."""
    pd.DataFrame(data).to_csv(path, index=False)


def test_load_agent1_data_successfully(tmp_path, monkeypatch):
    """Verify that Agent 1 loads its five required CSV files."""

    files = {
        "waiting": tmp_path / "waiting.csv",
        "anomalies": tmp_path / "anomalies.csv",
        "congestion": tmp_path / "congestion.csv",
        "risk": tmp_path / "risk.csv",
        "cleaned_ais": tmp_path / "cleaned_ais.csv",
    }

    for name, path in files.items():
        create_csv(path, {"test_column": [1, 2]})

    monkeypatch.setattr(
        agent_module, "WAITING_SEQUENCES_FILE", files["waiting"]
    )
    monkeypatch.setattr(
        agent_module, "ANOMALIES_FILE", files["anomalies"]
    )
    monkeypatch.setattr(
        agent_module, "CONGESTION_HOURLY_FILE", files["congestion"]
    )
    monkeypatch.setattr(
        agent_module, "MARITIME_RISK_INDICATORS_FILE", files["risk"]
    )
    monkeypatch.setattr(
        agent_module, "CLEANED_AIS_FILE", files["cleaned_ais"]
    )

    result = agent_module.load_agent1_data()

    assert len(result) == 5

    waiting, anomalies, congestion, risk, cleaned_ais = result

    for dataframe in result:
        assert isinstance(dataframe, pd.DataFrame)
        assert len(dataframe) == 2
        assert "test_column" in dataframe.columns


def test_load_agent1_data_raises_error_when_file_is_missing(
    tmp_path, monkeypatch
):
    """Verify that a missing input file raises FileNotFoundError."""

    monkeypatch.setattr(
        agent_module, "WAITING_SEQUENCES_FILE", tmp_path / "missing.csv"
    )
    monkeypatch.setattr(
        agent_module, "ANOMALIES_FILE", tmp_path / "anomalies.csv"
    )
    monkeypatch.setattr(
        agent_module, "CONGESTION_HOURLY_FILE", tmp_path / "congestion.csv"
    )
    monkeypatch.setattr(
        agent_module,
        "MARITIME_RISK_INDICATORS_FILE",
        tmp_path / "risk.csv",
    )
    monkeypatch.setattr(
        agent_module, "CLEANED_AIS_FILE", tmp_path / "cleaned_ais.csv"
    )

    with pytest.raises(FileNotFoundError, match="waiting"):
        agent_module.load_agent1_data()


def test_run_agent1_generates_json_output(tmp_path, monkeypatch):
    """Verify that run_agent1 creates a valid JSON output."""

    output_file = tmp_path / "agent1_test.json"

    waiting = pd.DataFrame({"mmsi": ["123456789"]})
    anomalies = pd.DataFrame({"mmsi": ["123456789"]})
    congestion = pd.DataFrame({"ais_messages": [100]})
    risk = pd.DataFrame({"indicator": ["test"]})
    cleaned_ais = pd.DataFrame({"mmsi": ["123456789"]})

    monkeypatch.setattr(
        agent_module,
        "load_agent1_data",
        lambda: (waiting, anomalies, congestion, risk, cleaned_ais),
    )

    monkeypatch.setattr(
        agent_module, "ensure_output_directory", lambda: None
    )

    monkeypatch.setattr(
        agent_module,
        "validate_waiting_sequences",
        lambda df: {
            "invalid_mask": pd.Series([False]),
            "review_mask": pd.Series([False]),
        },
    )

    monkeypatch.setattr(
        agent_module,
        "waiting_quality_scores",
        lambda df: pd.DataFrame({"quality_score": [100]}),
    )

    monkeypatch.setattr(
        agent_module,
        "summarize_anomalies",
        lambda df: {"total_anomalies": len(df)},
    )

    expected_payload = {
        "schema_version": "1.0.0",
        "agent_id": "agent1_test",
        "waiting_signals": [{"signal_id": "WAIT-001"}],
        "congestion_signals": [],
        "anomaly_signals": [],
        "risk_indicators": [],
    }

    monkeypatch.setattr(
        agent_module,
        "build_agent_payload",
        lambda **kwargs: expected_payload,
    )

    result = agent_module.run_agent1(output_path=output_file)

    assert result == expected_payload
    assert output_file.exists()

    with output_file.open("r", encoding="utf-8") as file:
        saved_payload = json.load(file)

    assert saved_payload == expected_payload


def test_run_agent1_passes_validation_results_to_payload(
    tmp_path, monkeypatch
):
    """Verify that validation and quality results reach the payload builder."""

    output_file = tmp_path / "agent1_test.json"

    waiting = pd.DataFrame({"mmsi": ["123456789"]})
    anomalies = pd.DataFrame({"mmsi": ["123456789"]})
    congestion = pd.DataFrame({"ais_messages": [100]})
    risk = pd.DataFrame({"indicator": ["test"]})
    cleaned_ais = pd.DataFrame({"mmsi": ["123456789"]})

    monkeypatch.setattr(
        agent_module,
        "load_agent1_data",
        lambda: (waiting, anomalies, congestion, risk, cleaned_ais),
    )
    monkeypatch.setattr(
        agent_module, "ensure_output_directory", lambda: None
    )

    review_mask = pd.Series([True, False])
    invalid_mask = pd.Series([False, False])
    quality = pd.DataFrame({"quality_score": [80, 100]})
    anomaly_summary = {"total_anomalies": 1}

    monkeypatch.setattr(
        agent_module,
        "validate_waiting_sequences",
        lambda df: {
            "invalid_mask": invalid_mask,
            "review_mask": review_mask,
        },
    )
    monkeypatch.setattr(
        agent_module,
        "waiting_quality_scores",
        lambda df: quality,
    )
    monkeypatch.setattr(
        agent_module,
        "summarize_anomalies",
        lambda df: anomaly_summary,
    )

    captured = {}

    def fake_build_agent_payload(**kwargs):
        captured.update(kwargs)
        return {"schema_version": "1.0.0"}

    monkeypatch.setattr(
        agent_module, "build_agent_payload", fake_build_agent_payload
    )

    result = agent_module.run_agent1(output_path=output_file)

    assert captured["waiting"] is waiting
    assert captured["anomalies"] is anomalies
    assert captured["congestion"] is congestion
    assert captured["risk"] is risk
    assert captured["cleaned_ais"] is cleaned_ais
    assert captured["waiting_quality"] is quality
    assert captured["wait_review_mask"] is review_mask
    assert captured["anomaly_summary"] is anomaly_summary
    assert result == {"schema_version": "1.0.0"}
    assert output_file.exists()


def test_run_agent1_propagates_missing_file_error(monkeypatch):
    """Verify that run_agent1 does not hide input loading errors."""

    monkeypatch.setattr(
        agent_module,
        "ensure_output_directory",
        lambda: None,
    )

    def raise_missing_file():
        raise FileNotFoundError("Required input file is missing")

    monkeypatch.setattr(
        agent_module, "load_agent1_data", raise_missing_file
    )

    with pytest.raises(FileNotFoundError, match="Required input file"):
        agent_module.run_agent1()
