
import matplotlib.pyplot as plt
import streamlit as st
import shap

from ml.explain import (
    calculate_global_importance,
    create_explainer,
    explain_prediction,
)
from ml.predict import feature_columns, predict_tumor


@st.cache_resource
def cached_explainer(_full_data, _model):
    return create_explainer(_full_data, _model)


def render_explainability(full_data, trained_models):

    st.title("🧠 Explainable AI")

    st.write(
        "Understand how tumor measurements influence "
        "the Logistic Regression model's predictions."
    )

    model = trained_models["Logistic Regression"]

    explainer, scaler, columns = cached_explainer(
        full_data,
        model,
    )

    st.info(
        "This page explains the Logistic Regression model "
        "using SHAP (SHapley Additive exPlanations). "
        "Positive SHAP values push the model output toward "
        "Benign, while negative values push it toward Malignant."
    )

    # -----------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # -----------------------------------------

    st.header("1. Global Feature Importance")

    st.write(
        "These features have the highest average impact "
        "on the model output across the dataset."
    )

    importance = calculate_global_importance(
        explainer,
        scaler,
        full_data,
        columns,
    )

    top_features = importance.head(15).sort_values(
        "Mean Absolute SHAP Value",
        ascending=True,
    )

    st.bar_chart(
        top_features.set_index("Feature"),
        horizontal=True,
    )

    # -----------------------------------------
    # INDIVIDUAL EXPLANATION
    # -----------------------------------------

    st.divider()

    st.header("2. Individual Prediction Explanation")

    st.write(
        "Select a sample from the original dataset "
        "to inspect its prediction and feature contributions."
    )

    sample_index = st.number_input(
        "Select Sample Number",
        min_value=1,
        max_value=len(full_data),
        value=1,
        step=1,
    )

    patient = full_data[columns].iloc[
        [int(sample_index) - 1]
    ]

    result = predict_tumor(
        model,
        patient,
        columns,
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Sample Number",
        int(sample_index),
    )

    col2.metric(
        "Prediction",
        result["label"],
    )

    col3.metric(
        "Highest Class Probability",
        f"{result['confidence']:.2f}%",
    )

    explanation = explain_prediction(
        explainer,
        scaler,
        patient,
        columns,
    )

    st.subheader("SHAP Waterfall Explanation")

    st.caption(
        "Each bar shows how a feature moves the model output "
        "away from or toward the average model output. "
        "Red indicates a positive contribution toward Benign; "
        "blue indicates a negative contribution toward Benign."
    )

    figure = plt.figure(figsize=(11, 7))

    shap.plots.waterfall(
        explanation[0],
        max_display=15,
        show=False,
    )

    st.pyplot(
        plt.gcf(),
        use_container_width=True,
    )

    plt.close(plt.gcf())

    st.warning(
        "SHAP explains the model's output, not a medical condition. "
        "These explanations are for educational purposes only "
        "and must not be used for medical diagnosis."
    )
