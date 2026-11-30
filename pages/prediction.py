
from datetime import datetime

import pandas as pd
import streamlit as st

from ml.config import DEFAULT_MODEL, MODEL_NAMES
from ml.predict import feature_columns, predict_tumor


def render_prediction(full_data, trained_models):

    st.title("🔬 Breast Cancer Prediction")

    st.write(
        "Enter tumor measurements to predict the tumor classification."
    )

    selected_model = st.radio(
        "Select a model",
        MODEL_NAMES,
        index=MODEL_NAMES.index(DEFAULT_MODEL),
        horizontal=True,
    )

    st.caption(
        "Logistic Regression is the default because it had the highest "
        "accuracy on the test set. Logistic Regression and KNN scale "
        "measurements inside their pipelines. Random Forest does not."
    )

    st.subheader("Tumor Measurements")

    feature_names = feature_columns(full_data)
    feature_data = full_data[feature_names]

    feature_min = feature_data.min()
    feature_max = feature_data.max()

    # Use the first dataset sample as default input values.
    sample_values = feature_data.iloc[0]

    # -------------------------------------------------
    # PREDICTION FORM
    # -------------------------------------------------

    with st.form("prediction_form"):

        input_values = []

        cols = st.columns(3)

        for i, feature in enumerate(feature_names):

            with cols[i % 3]:

                value = st.number_input(
                    feature.title(),
                    min_value=float(feature_min[feature]),
                    max_value=float(feature_max[feature]),
                    value=float(sample_values[feature]),
                    format="%.6f",
                )

                input_values.append(value)

        submitted = st.form_submit_button(
            "Predict",
            use_container_width=True,
        )

    # -------------------------------------------------
    # PROCESS PREDICTION
    # -------------------------------------------------

    if submitted:

        input_data = pd.DataFrame(
            [input_values],
            columns=feature_names,
        )

        result = predict_tumor(
            trained_models[selected_model],
            input_data,
        )

        record = {
            "Date & Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Model": selected_model,
            "Prediction": result["label"],
            "Highest Class Probability (%)": result["confidence"],
            **dict(zip(feature_names, input_values)),
        }

        st.session_state.prediction_history.append(record)

        # -------------------------------------------------
        # DISPLAY PREDICTION RESULT
        # -------------------------------------------------

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if result["prediction"] == 0:

                st.error(
                    "🔴 Malignant (Cancerous)"
                )

            else:

                st.success(
                    "🟢 Benign (Non-Cancerous)"
                )

        with col2:

            st.metric(
                "Highest Class Probability",
                f"{result['confidence']:.2f}%",
            )

        probability_columns = st.columns(2)

        probability_columns[0].metric(
            "Malignant probability",
            f"{result['probabilities']['Malignant'] * 100:.2f}%",
        )

        probability_columns[1].metric(
            "Benign probability",
            f"{result['probabilities']['Benign'] * 100:.2f}%",
        )

        st.caption(f"Predicted with {selected_model}.")

        st.warning(
            "Model probabilities are not clinical risk estimates or "
            "diagnostic certainty. This result is for educational "
            "purposes only and is not a medical diagnosis."
        )
