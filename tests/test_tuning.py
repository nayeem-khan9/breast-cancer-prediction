
import pandas as pd

from ml.config import DATA_PATH
from ml.pipelines import load_training_frame
from ml.tuning import (
    CV_SPLITS,
    PARAMETER_GRIDS,
    tune_models,
)


def test_tuning_returns_all_models_and_metrics():

    data = load_training_frame(DATA_PATH)

    models, results, x_test, y_test = tune_models(data)

    assert len(models) == 3
    assert len(results) == 3

    assert set(models) == set(PARAMETER_GRIDS)

    expected_columns = {
        "Model",
        "Best Parameters",
        "CV Accuracy (%)",
        "CV Precision (%)",
        "CV Recall (%)",
        "CV F1-Score (%)",
        "CV Malignant Recall (%)",
    }

    assert expected_columns.issubset(results.columns)

    assert len(x_test) == 114
    assert len(y_test) == 114


def test_tuning_metrics_are_valid():

    data = load_training_frame(DATA_PATH)

    _, results, _, _ = tune_models(data)

    metric_columns = [
        "CV Accuracy (%)",
        "CV Precision (%)",
        "CV Recall (%)",
        "CV F1-Score (%)",
        "CV Malignant Recall (%)",
    ]

    for column in metric_columns:
        assert results[column].between(0, 100).all()


def test_cross_validation_uses_five_folds():

    assert CV_SPLITS == 5


def test_parameter_grids_cover_all_models():

    assert set(PARAMETER_GRIDS) == {
        "Logistic Regression",
        "KNN",
        "Random Forest",
    }

    for grid in PARAMETER_GRIDS.values():
        assert grid
