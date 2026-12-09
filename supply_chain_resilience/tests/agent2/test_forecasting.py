
import pandas as pd
import pytest

from src.agent2.config import FEATURE_COLUMNS
from src.agent2.data_processing import load_agent2_data
from src.agent2.forecasting import (
    load_model,
    get_forecast_summary,
    predict,
)


def test_load_model():
    model = load_model()

    assert model is not None
    assert model.n_features_in_ == 21
    assert model.n_features_in_ == len(FEATURE_COLUMNS)


def test_forecast_summary():
    data = load_agent2_data()

    summary = get_forecast_summary(data["forecasts"])

    assert len(summary) == 28
    assert "date" in summary.columns
    assert "total_predicted_sales" in summary.columns
    assert summary["date"].is_monotonic_increasing


def test_forecast_summary_total():
    data = load_agent2_data()

    summary = get_forecast_summary(data["forecasts"])

    total = summary["total_predicted_sales"].sum()

    assert round(total, 2) == 22951.99


def test_predict_rejects_missing_features():
    model = load_model()

    incomplete_data = pd.DataFrame({
        "lag_7": [1.0]
    })

    with pytest.raises(ValueError):
        predict(model, incomplete_data)
