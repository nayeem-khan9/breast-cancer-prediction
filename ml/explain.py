
import shap
import pandas as pd

from ml.predict import feature_columns


BACKGROUND_SIZE = 100
RANDOM_STATE = 42


def create_explainer(full_data, model):
    """
    Create a SHAP LinearExplainer for the Logistic Regression pipeline.
    """

    columns = feature_columns(full_data)

    background = (
        full_data[columns]
        .sample(
            n=min(BACKGROUND_SIZE, len(full_data)),
            random_state=RANDOM_STATE,
        )
    )

    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]

    background_scaled = scaler.transform(background)

    explainer = shap.LinearExplainer(
        classifier,
        background_scaled,
    )

    return explainer, scaler, columns


def explain_prediction(
    explainer,
    scaler,
    patient_data,
    columns,
):
    """
    Calculate SHAP values for one patient's measurements.
    """

    features = patient_data.loc[:, columns]
    scaled_features = scaler.transform(features)

    explanation = explainer(scaled_features)

    return explanation


def calculate_global_importance(
    explainer,
    scaler,
    full_data,
    columns,
):
    """
    Calculate mean absolute SHAP importance for all features.
    """

    sample = full_data[columns]
    scaled_sample = scaler.transform(sample)

    explanation = explainer(scaled_sample)

    importance = pd.DataFrame({
        "Feature": columns,
        "Mean Absolute SHAP Value": (
            abs(explanation.values).mean(axis=0)
        ),
    })

    return importance.sort_values(
        "Mean Absolute SHAP Value",
        ascending=False,
    ).reset_index(drop=True)
