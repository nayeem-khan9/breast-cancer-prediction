import pytest

from ml.config import CLASS_LABELS, DEFAULT_MODEL
from ml.evaluate import accuracy_by_model, compare_models, split_features_and_target
from ml.predict import feature_columns, load_datasets, load_models, predict_tumor, prepare_input


def test_default_model_is_logistic_regression():
    assert DEFAULT_MODEL == "Logistic Regression"


def test_every_saved_model_can_predict_one_tumor():
    full_data, _ = load_datasets()
    columns = feature_columns(full_data)
    sample = full_data.iloc[[0]][columns]
    models = load_models()

    for name, model in models.items():
        result = predict_tumor(model, sample)

        assert result["label"] in CLASS_LABELS.values()
        assert 0 <= result["confidence"] <= 100
        assert set(result["probabilities"]) == {"Malignant", "Benign"}
        assert result["probabilities"][result["label"]] == max(
            result["probabilities"].values()
        )
        assert name in models


def test_known_malignant_sample_stays_malignant_for_logistic_regression():
    full_data, _ = load_datasets()
    columns = feature_columns(full_data)
    sample = full_data.iloc[[0]][columns]
    model = load_models()["Logistic Regression"]

    result = predict_tumor(model, sample.to_dict(orient="records")[0])

    assert int(full_data.iloc[0]["target"]) == 0
    assert result["prediction"] == 0
    assert result["label"] == "Malignant"


def test_prepare_input_rejects_missing_and_non_numeric_values():
    columns = ["mean radius", "mean texture"]

    with pytest.raises(ValueError, match="Missing measurements"):
        prepare_input({"mean radius": 12.0}, columns)

    with pytest.raises(ValueError, match="numeric"):
        prepare_input({"mean radius": "high", "mean texture": 10}, columns)


def test_reported_accuracies_match_the_held_out_test_set():
    _, test_data = load_datasets()
    features, target = split_features_and_target(test_data)
    scores = accuracy_by_model(load_models(), features, target)

    assert scores["Logistic Regression"] == pytest.approx(98.2456, abs=0.01)
    assert scores["KNN"] == pytest.approx(95.6140, abs=0.01)
    assert scores["Random Forest"] == pytest.approx(95.6140, abs=0.01)

    comparison = compare_models(load_models(), features, target)
    assert list(comparison["Model"]) == [
        "Logistic Regression",
        "KNN",
        "Random Forest",
    ]
    assert comparison["Accuracy"].tolist() == pytest.approx(
        [98.24561403508771, 95.6140350877193, 95.6140350877193]
    )
