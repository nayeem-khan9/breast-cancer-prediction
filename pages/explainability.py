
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

    st.subheader("SHAP Feature Impact")

    st.caption(
        "Green bars show contributions toward Benign, while "
        "red bars show contributions toward Malignant."
    )

    shap_values = explanation[0].values
    feature_names = explanation[0].feature_names

    if feature_names is None:
        feature_names = columns

    top_indices = sorted(
        range(len(shap_values)),
        key=lambda i: abs(shap_values[i]),
        reverse=True,
    )[:15]

    top_indices.reverse()

    values = [shap_values[i] for i in top_indices]
    names = [feature_names[i] for i in top_indices]

    colors = [
        "#2E7D32" if value >= 0 else "#C62828"
        for value in values
    ]

    figure, axis = plt.subplots(figsize=(12, 8))
    figure.patch.set_facecolor("#FFFFFF")
    axis.set_facecolor("#FFFFFF")

    axis.barh(
        names,
        values,
        color=colors,
        height=0.65,
        edgecolor="none",
    )

    axis.axvline(
        0,
        color="#64748B",
        linewidth=1,
        alpha=0.8,
    )

    max_value = max(abs(value) for value in values)
    limit = max_value * 1.30 if max_value > 0 else 1

    axis.set_xlim(-limit, limit)

    for index, value in enumerate(values):
        offset = limit * 0.015

        axis.text(
            value + (offset if value >= 0 else -offset),
            index,
            f"{value:+.4f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
            color="#1E293B",
        )

    axis.set_title(
        "Individual Prediction — SHAP Feature Impact",
        fontsize=15,
        fontweight="bold",
        color="#1E293B",
        pad=18,
    )

    axis.set_xlabel(
        "SHAP Value",
        fontsize=10,
        color="#475569",
    )

    axis.tick_params(axis="both", labelsize=9)
    axis.grid(axis="x", linestyle="--", alpha=0.2)
    axis.set_axisbelow(True)

    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_visible(False)

    figure.tight_layout()

    st.pyplot(figure, use_container_width=True)
    plt.close(figure)

    st.warning(
        "SHAP explains the model's output, not a medical condition. "
        "These explanations are for educational purposes only "
        "and must not be used for medical diagnosis."
    )
