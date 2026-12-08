
import logging

import pandas as pd

from src.agent1.config import (
    WAITING_SEQUENCES_FILE,
    ANOMALIES_FILE,
    CONGESTION_HOURLY_FILE,
    MARITIME_RISK_INDICATORS_FILE,
    CLEANED_AIS_FILE,
    AGENT1_SIGNALS_FILE,
    ensure_output_directory,
)

from src.agent1.signal_generator import (
    waiting_quality_scores,
    validate_waiting_sequences,
    summarize_anomalies,
    build_agent_payload,
    write_agent_payload,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def load_agent1_data():
    """Load all datasets required by Agent 1."""

    files = {
        "waiting": WAITING_SEQUENCES_FILE,
        "anomalies": ANOMALIES_FILE,
        "congestion": CONGESTION_HOURLY_FILE,
        "risk": MARITIME_RISK_INDICATORS_FILE,
        "cleaned_ais": CLEANED_AIS_FILE,
    }

    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Required Agent 1 file not found: {name} -> {path}"
            )

    waiting = pd.read_csv(files["waiting"])
    anomalies = pd.read_csv(files["anomalies"])
    congestion = pd.read_csv(files["congestion"])
    risk = pd.read_csv(files["risk"])
    cleaned_ais = pd.read_csv(files["cleaned_ais"], low_memory=False)

    return waiting, anomalies, congestion, risk, cleaned_ais


def run_agent1(output_path=None):
    """Execute Agent 1 and generate its structured JSON output."""

    logger.info("Starting Agent 1: External Signal Collector")

    ensure_output_directory()

    (
        waiting,
        anomalies,
        congestion,
        risk,
        cleaned_ais,
    ) = load_agent1_data()

    logger.info("Input datasets loaded successfully")

    validation = validate_waiting_sequences(waiting)

    quality = waiting_quality_scores(waiting)
    anomaly_summary = summarize_anomalies(anomalies)

    logger.info(
        "Waiting validation: %d invalid, %d requiring review",
        int(validation["invalid_mask"].sum()),
        int(validation["review_mask"].sum()),
    )

    payload = build_agent_payload(
        waiting=waiting,
        anomalies=anomalies,
        congestion=congestion,
        cleaned_ais=cleaned_ais,
        risk=risk,
        waiting_quality=quality,
        wait_review_mask=validation["review_mask"],
        anomaly_summary=anomaly_summary,
    )

    destination = output_path or AGENT1_SIGNALS_FILE

    write_agent_payload(payload, destination)

    logger.info("Agent 1 execution completed successfully")
    logger.info("Output file: %s", destination)

    return payload


if __name__ == "__main__":
    result = run_agent1()

    print("\n========== AGENT 1 SUMMARY ==========")
    print("Waiting signals:", len(result["waiting_signals"]))
    print("Congestion signals:", len(result["congestion_signals"]))
    print("Anomaly signals:", len(result["anomaly_signals"]))
    print("Risk indicators:", len(result["risk_indicators"]))
    print("Output:", AGENT1_SIGNALS_FILE)
    print("=====================================")
