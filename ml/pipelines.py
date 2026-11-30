import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import (
    MODEL_FILES,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def build_logistic_pipeline():
    """Scale features, then fit logistic regression.

    Distance is not involved, but the 30 measurements use different units.
    Scaling keeps the linear model from being dominated by area and perimeter.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=10000)),
    ])


def build_knn_pipeline():
    """Scale features, then classify with 5-nearest neighbors."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5)),
    ])


def build_random_forest_pipeline():
    """Random Forest does not need scaled features."""
    return Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
        )),
    ])


PIPELINE_BUILDERS = {
    "Logistic Regression": build_logistic_pipeline,
    "KNN": build_knn_pipeline,
    "Random Forest": build_random_forest_pipeline,
}


def split_dataset(dataframe):
    features = dataframe.drop(columns=TARGET_COLUMN)
    target = dataframe[TARGET_COLUMN]

    return train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )


def train_models(dataframe):
    """Fit the three pipelines on the same stratified split used by the app."""
    x_train, x_test, y_train, y_test = split_dataset(dataframe)
    fitted = {}

    for name, builder in PIPELINE_BUILDERS.items():
        pipeline = builder()
        pipeline.fit(x_train, y_train)
        fitted[name] = pipeline

    return fitted, x_test, y_test


def save_models(fitted_models, models_dir=MODELS_DIR):
    models_dir.mkdir(parents=True, exist_ok=True)

    for name, pipeline in fitted_models.items():
        joblib.dump(pipeline, models_dir / MODEL_FILES[name])


def load_training_frame(path):
    return pd.read_csv(path)
