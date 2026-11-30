
import numpy as np
import pandas as pd
import pytest

from ml.batch_predict import predict_batch


class FakeModel:

    classes_ = np.array([0, 1])

    def predict(self, features):
        return np.array([0 if value < 15 else 1
                         for value in features["mean radius"]])

    def predict_proba(self, features):
        probabilities = []

        for value in features["mean radius"]:
            if value < 15:
                probabilities.append([0.9, 0.1])
            else:
                probabilities.append([0.2, 0.8])

        return np.array(probabilities)


@pytest.fixture
def feature_columns():
    return ["mean radius", "mean texture"]


@pytest.fixture
def valid_data():
    return pd.DataFrame({
        "mean radius": [12.0, 18.0],
        "mean texture": [15.0, 20.0],
    })


def test_batch_prediction_returns_expected_results(
    feature_columns, valid_data
):
    results = predict_batch(
        FakeModel(), valid_data, feature_columns
    )

    assert len(results) == 2
    assert list(results["Prediction"]) == [
        "Malignant", "Benign"
    ]
    assert list(results["Highest Class Probability (%)"]) == [
        90.0, 80.0
    ]


def test_missing_column_raises_error(feature_columns, valid_data):
    data = valid_data.drop(columns=["mean texture"])

    with pytest.raises(ValueError, match="Missing required columns"):
        predict_batch(FakeModel(), data, feature_columns)


def test_extra_column_raises_error(feature_columns, valid_data):
    data = valid_data.copy()
    data["unexpected"] = [1, 2]

    with pytest.raises(ValueError, match="Unexpected columns"):
        predict_batch(FakeModel(), data, feature_columns)


def test_non_numeric_value_raises_error(
    feature_columns, valid_data
):
    data = valid_data.copy()
    data["mean radius"] = data["mean radius"].astype(object)
    data.loc[0, "mean radius"] = "invalid"

    with pytest.raises(ValueError, match="numeric"):
        predict_batch(FakeModel(), data, feature_columns)


def test_empty_data_raises_error(feature_columns):
    data = pd.DataFrame(columns=feature_columns)

    with pytest.raises(ValueError, match="empty"):
        predict_batch(FakeModel(), data, feature_columns)


def test_duplicate_columns_raise_error(feature_columns):
    data = pd.DataFrame(
        [[12.0, 15.0]],
        columns=["mean radius", "mean radius"]
    )

    with pytest.raises(ValueError, match="Duplicate"):
        predict_batch(FakeModel(), data, feature_columns)
