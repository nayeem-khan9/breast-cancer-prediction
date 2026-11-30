import pandas as pd
import streamlit as st

from ml.evaluate import (
    classification_frame,
    confusion_frame,
    split_features_and_target,
)


def render_evaluation(test_data, trained_models):

    st.title("📈 Model Evaluation")

    st.write(
        "Evaluate the performance of the three trained Machine Learning models."
    )

    st.divider()

    # -------------------------------------------------
    # PREPARE TEST DATA
    # -------------------------------------------------

    X_test, y_test = split_features_and_target(test_data)

    # -------------------------------------------------
    # MODEL SELECTION
    # -------------------------------------------------

    st.subheader("🔍 Select Model")

    model_options = list(trained_models.keys())

    selected_model = st.radio(
        "Choose a model to evaluate:",
        model_options,
        horizontal=True,
    )

    # Generate predictions only for selected model
    predictions = trained_models[selected_model].predict(X_test)

    st.success(
        f"Currently Evaluating: **{selected_model}**"
    )

    st.divider()

    # -------------------------------------------------
    # CONFUSION MATRIX
    # -------------------------------------------------

    st.subheader("📊 Confusion Matrix")

    cm_df = confusion_frame(
        y_test,
        predictions,
    )

    def style_confusion_matrix(row):

        if row.name == "Actual Malignant":
            color = "#F0F6FC"
            text_color = "#172B4D"

        else:
            color = "#C9DDF0"
            text_color = "#17365D"

        return [
            f"background-color: {color}; color: {text_color}"
        ] * len(row)

    st.dataframe(
        cm_df.style
        .format("{:.0f}")
        .apply(
            style_confusion_matrix,
            axis=1,
        ),
        use_container_width=True,
    )

    st.caption(
        "The matrix shows the actual and predicted classifications "
        "of Malignant and Benign cases."
    )

    st.divider()

    # -------------------------------------------------
    # CLASSIFICATION REPORT
    # -------------------------------------------------

    st.subheader("📋 Classification Report")

    report_df = classification_frame(
        y_test,
        predictions,
    )

    score_columns = [
        "precision",
        "recall",
        "f1-score",
    ]

    row_scores = report_df[
        score_columns
    ].mean(axis=1)

    min_score = row_scores.min()
    max_score = row_scores.max()

    def style_classification_report(row):

        score = row_scores.loc[row.name]

        colors = [
            "#F0F6FC",
            "#D9E8F5",
            "#B8D4EB",
            "#8DB9DC",
            "#5D99C8",
        ]

        if pd.isna(score) or max_score == min_score:
            color_index = 2

        else:
            color_index = round(
                (score - min_score) /
                (max_score - min_score) * 4
            )

        color = colors[color_index]

        return [
            f"background-color: {color}; color: #172B4D"
        ] * len(row)

    st.dataframe(
        report_df.style
        .format("{:.4f}")
        .apply(
            style_classification_report,
            axis=1,
        ),
        use_container_width=True,
    )

    st.caption(
        "Precision, Recall and F1-score measure the classification "
        "performance of each class. Support represents the number "
        "of actual samples."
    )

    # -------------------------------------------------
    # MODEL CALIBRATION
    # -------------------------------------------------

    st.divider()
    st.subheader("🎯 Model Calibration")

    from ml.evaluate import calibration_frame

    calibration_data = calibration_frame(
        trained_models[selected_model],
        X_test,
        y_test,
    )

    st.write(
        "This chart compares predicted malignant probabilities "
        "with the observed malignant frequency."
    )

    st.line_chart(
        calibration_data.set_index("Mean Predicted Probability")[
            "Observed Malignant Frequency"
        ],
        x_label="Mean Predicted Probability",
        y_label="Observed Malignant Frequency",
    )

    st.caption(
        "A perfectly calibrated model would have predicted probabilities "
        "close to the observed frequencies. This chart is based on the "
        "held-out test samples and may vary with the small sample size."
    )
