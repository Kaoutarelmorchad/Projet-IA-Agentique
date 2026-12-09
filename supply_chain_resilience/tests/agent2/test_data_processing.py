
from src.agent2.data_processing import (
    load_agent2_data,
    load_forecast_json,
    load_forecast_csv,
    validate_forecasts,
)


def test_load_forecast_json():
    """Vérifie le chargement et la structure du fichier JSON."""

    data = load_forecast_json()

    assert isinstance(data, dict)
    assert "metadata" in data
    assert "summary" in data
    assert "daily_forecasts" in data
    assert "category_forecasts" in data
    assert "series_forecasts" in data


def test_load_forecast_csv():
    """Vérifie le chargement et la qualité du fichier CSV."""

    df = load_forecast_csv()

    assert not df.empty
    assert len(df) == 16800
    assert df["id"].nunique() == 600
    assert df["predicted_sales"].notna().all()
    assert (df["predicted_sales"] >= 0).all()


def test_validate_forecasts():
    """Vérifie la cohérence entre les prévisions CSV et JSON."""

    data = load_forecast_json()
    df = load_forecast_csv()

    result = validate_forecasts(df, data)

    assert result["valid"] is True
    assert result["series_count"] == 600
    assert result["forecast_count"] == 16800
    assert result["day_count"] == 28


def test_load_agent2_data():
    """Vérifie le chargement global des données de l'Agent 2."""

    result = load_agent2_data()

    assert "json" in result
    assert "forecasts" in result
    assert "validation" in result

    validation = result["validation"]

    assert validation["valid"] is True
    assert validation["series_count"] == 600
    assert validation["forecast_count"] == 16800
    assert validation["day_count"] == 28

    assert len(result["forecasts"]) == 16800
