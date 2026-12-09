
from pathlib import Path
from types import SimpleNamespace

import src.agent2.agent as agent_module


def test_agent_initialization(monkeypatch):
    monkeypatch.setattr(
        agent_module,
        "load_model",
        lambda: SimpleNamespace()
    )

    monkeypatch.setattr(
        agent_module,
        "load_agent2_data",
        lambda: {
            "json": {},
            "forecasts": [],
            "validation": True,
        }
    )

    agent = agent_module.DemandForecastingAgent()
    agent.initialize()

    assert agent.model is not None
    assert agent.data is not None


def test_agent_generates_signals():
    agent = agent_module.DemandForecastingAgent()

    agent.data = {
        "json": {
            "metadata": {
                "model": "RandomForestRegressor",
                "forecast_origin": "2016-05-22",
                "forecast_start": "2016-05-23",
                "forecast_end": "2016-06-19",
                "forecast_horizon_days": 28,
                "dataset": "M5 Forecasting",
                "scope": "Test",
            },
            "summary": {
                "total_predicted_sales": 22951.99,
                "average_daily_predicted_sales": 819.71,
            },
            "daily_forecasts": [
                {
                    "date": "2016-05-23",
                    "total_predicted_sales": 715.82,
                }
            ],
            "category_forecasts": [
                {
                    "category": "FOODS",
                    "total_predicted_sales": 12498.73,
                }
            ],
        }
    }

    signals = agent.generate_signals()

    assert len(signals["daily_signals"]) == 1
    assert len(signals["category_signals"]) == 1
    assert signals["daily_signals"][0]["predicted_sales"] == 715.82


def test_agent_requires_initialization():
    agent = agent_module.DemandForecastingAgent()

    try:
        agent.generate_signals()
        assert False, "Une erreur aurait dû être déclenchée."
    except RuntimeError:
        pass


def test_agent_run(monkeypatch, tmp_path):
    dummy_json = {
        "metadata": {
            "model": "RandomForestRegressor",
            "forecast_origin": "2016-05-22",
            "forecast_start": "2016-05-23",
            "forecast_end": "2016-06-19",
            "forecast_horizon_days": 28,
            "dataset": "M5 Forecasting",
            "scope": "Test",
        },
        "summary": {
            "total_predicted_sales": 715.82,
            "average_daily_predicted_sales": 715.82,
        },
        "daily_forecasts": [
            {
                "date": "2016-05-23",
                "total_predicted_sales": 715.82,
            }
        ],
        "category_forecasts": [
            {
                "category": "FOODS",
                "total_predicted_sales": 715.82,
            }
        ],
    }

    monkeypatch.setattr(
        agent_module,
        "load_model",
        lambda: SimpleNamespace()
    )

    monkeypatch.setattr(
        agent_module,
        "load_agent2_data",
        lambda: {
            "json": dummy_json,
            "forecasts": [1],
            "validation": True,
        }
    )

    output_file = tmp_path / "agent2_test_signals.json"

    monkeypatch.setattr(
        agent_module,
        "save_demand_signals",
        lambda signals: output_file
    )

    agent = agent_module.DemandForecastingAgent()
    signals = agent.run()

    assert len(signals["daily_signals"]) == 1
    assert len(signals["category_signals"]) == 1
    assert isinstance(output_file, Path)
