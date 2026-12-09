
import pytest

from src.agent2.evaluation import evaluate_forecasts


def test_evaluation_metrics():
    y_true = [10, 20, 30, 40]
    y_pred = [12, 18, 33, 37]

    result = evaluate_forecasts(y_true, y_pred)

    assert result["MAE"] == pytest.approx(2.5)
    assert result["RMSE"] == pytest.approx(2.5495097568)
    assert result["WAPE_percent"] == pytest.approx(10.0)
    assert result["observations"] == 4


def test_evaluation_rejects_different_lengths():
    with pytest.raises(ValueError):
        evaluate_forecasts([10, 20], [10])


def test_evaluation_rejects_empty_data():
    with pytest.raises(ValueError):
        evaluate_forecasts([], [])


def test_evaluation_rejects_negative_values():
    with pytest.raises(ValueError):
        evaluate_forecasts([10, -5], [10, 5])


def test_evaluation_rejects_non_finite_values():
    with pytest.raises(ValueError):
        evaluate_forecasts([10, float("nan")], [10, 12])
