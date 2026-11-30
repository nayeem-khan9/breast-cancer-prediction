import pandas as pd

from ml.config import DATA_PATH
from ml.pipelines import (
    PIPELINE_BUILDERS,
    build_knn_pipeline,
    build_logistic_pipeline,
    build_random_forest_pipeline,
    train_models,
)
from ml.predict import load_datasets, load_models


def test_logistic_and_knn_scale_features():
    logistic = build_logistic_pipeline()
    knn = build_knn_pipeline()

    assert list(logistic.named_steps) == ["scaler", "classifier"]
    assert list(knn.named_steps) == ["scaler", "classifier"]
    assert logistic.named_steps["classifier"].max_iter == 10000
    assert knn.named_steps["classifier"].n_neighbors == 5


def test_random_forest_is_unscaled():
    forest = build_random_forest_pipeline()

    assert list(forest.named_steps) == ["classifier"]
    assert forest.named_steps["classifier"].n_estimators == 100
    assert forest.named_steps["classifier"].random_state == 42


def test_saved_models_match_pipeline_shapes():
    saved = load_models()

    assert list(saved) == list(PIPELINE_BUILDERS)

    for name, pipeline in saved.items():
        expected = list(PIPELINE_BUILDERS[name]().named_steps)
        assert list(pipeline.named_steps) == expected


def test_retraining_reproduces_saved_predictions():
    full_data, test_data = load_datasets()
    fitted, _, _ = train_models(full_data)
    saved = load_models()
    features = test_data.drop(columns="target")

    for name in saved:
        retrained = fitted[name].predict(features)
        original = saved[name].predict(features)
        assert list(retrained) == list(original)


def test_training_split_matches_saved_test_file():
    full_data, test_data = load_datasets()
    _, x_test, y_test = train_models(pd.read_csv(DATA_PATH))

    expected = x_test.copy()
    expected["target"] = y_test.to_numpy()

    pd.testing.assert_frame_equal(
        test_data.reset_index(drop=True),
        expected.reset_index(drop=True),
    )
