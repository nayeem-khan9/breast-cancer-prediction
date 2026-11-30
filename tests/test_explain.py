
import numpy as np
import pandas as pd
import pytest

from ml.explain import (
    create_explainer,
    explain_prediction,
    calculate_global_importance,
)
from ml.predict import load_datasets, load_models, feature_columns


@pytest.fixture(scope="module")
def explanation_setup():
    full_data, _ = load_datasets()
    models = load_models()

    model = models["Logistic Regression"]
    columns = feature_columns(full_data)

    explainer, scaler, columns = create_explainer(
        full_data,
        model,
    )

    return full_data, explainer, scaler, columns


def test_create_explainer_returns_valid_objects(explanation_setup):
    _, explainer, scaler, columns = explanation_setup

    assert explainer is not None
    assert scaler is not None
    assert len(columns) == 30


def test_individual_explanation_has_30_features(explanation_setup):
    full_data, explainer, scaler, columns = explanation_setup

    patient = full_data[columns].iloc[[0]]

    explanation = explain_prediction(
        explainer,
        scaler,
        patient,
        columns,
    )

    assert explanation.values.shape == (1, 30)
    assert np.isfinite(explanation.values).all()


def test_global_importance_returns_sorted_features(explanation_setup):
    full_data, explainer, scaler, columns = explanation_setup

    importance = calculate_global_importance(
        explainer,
        scaler,
        full_data,
        columns,
    )

    assert len(importance) == 30
    assert list(importance.columns) == [
        "Feature",
        "Mean Absolute SHAP Value",
    ]

    values = importance["Mean Absolute SHAP Value"].to_numpy()

    assert np.isfinite(values).all()
    assert np.all(values >= 0)
    assert np.all(values[:-1] >= values[1:])


def test_explanation_rejects_missing_feature(explanation_setup):
    full_data, explainer, scaler, columns = explanation_setup

    patient = full_data[columns].iloc[[0]].drop(
        columns=[columns[0]]
    )

    with pytest.raises(KeyError):
        explain_prediction(
            explainer,
            scaler,
            patient,
            columns,
        )

