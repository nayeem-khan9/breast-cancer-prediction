import pandas as pd
import pytest

from ml.evaluate import compare_models


class FixedPredictionModel:

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, features):
        return self.predictions


def test_malignant_recall_and_false_negatives():

    # Actual class labels: 0 = Malignant, 1 = Benign
    target = pd.Series([0, 0, 0, 1, 1, 1])

    features = pd.DataFrame({
        "feature_1": [10, 20, 30, 40, 50, 60]
    })

    # One malignant case is incorrectly predicted as benign.
    predictions = [0, 1, 0, 0, 1, 1]

    models = {
        "Test Model": FixedPredictionModel(predictions)
    }

    result = compare_models(models, features, target)

    # 2 out of 3 malignant cases correctly identified.
    assert result.loc[0, "Malignant Recall"] == pytest.approx(
        66.6667, rel=1e-4
    )

    # One actual malignant case predicted as benign.
    assert result.loc[0, "False Negatives"] == 1


class FixedProbabilityModel(FixedPredictionModel):

    def predict_proba(self, features):
        return [
            [0.90, 0.10],
            [0.40, 0.60],
            [0.80, 0.20],
            [0.20, 0.80],
            [0.10, 0.90],
            [0.30, 0.70],
        ]


def test_specificity_roc_auc_and_brier_score():

    from ml.evaluate import compare_models

    target = pd.Series([0, 0, 0, 1, 1, 1])

    features = pd.DataFrame({
        "feature_1": [10, 20, 30, 40, 50, 60]
    })

    predictions = [0, 1, 0, 0, 1, 1]

    models = {
        "Test Model": FixedProbabilityModel(predictions)
    }

    result = compare_models(models, features, target)

    assert result.loc[0, "Specificity (%)"] == pytest.approx(
        66.6667, rel=1e-4
    )

    assert 0 <= result.loc[0, "ROC-AUC"] <= 1

    assert 0 <= result.loc[0, "Brier Score"] <= 1


def test_calibration_frame_returns_valid_probabilities():

    from ml.evaluate import calibration_frame

    target = pd.Series([0, 0, 0, 1, 1, 1])

    features = pd.DataFrame({
        "feature_1": [10, 20, 30, 40, 50, 60]
    })

    model = FixedProbabilityModel([0, 1, 0, 0, 1, 1])

    result = calibration_frame(
        model,
        features,
        target,
        n_bins=3,
    )

    assert not result.empty

    assert list(result.columns) == [
        "Mean Predicted Probability",
        "Observed Malignant Frequency",
    ]

    assert result["Mean Predicted Probability"].between(0, 1).all()
    assert result["Observed Malignant Frequency"].between(0, 1).all()
