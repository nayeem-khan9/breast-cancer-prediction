
from io import BytesIO
from datetime import datetime

import pandas as pd
import streamlit as st

from ml.config import DEFAULT_MODEL, MODEL_NAMES
from ml.predict import feature_columns
from ml.batch_predict import predict_batch


def render_batch_prediction(full_data, trained_models):

    st.title("📊 Batch Prediction")

    st.write(
        "Upload a CSV file containing tumor measurements "
        "to predict multiple patients at once."
    )

    selected_model = st.radio(
        "Select a model",
        MODEL_NAMES,
        index=MODEL_NAMES.index(DEFAULT_MODEL),
        horizontal=True,
        key="batch_selected_model",
    )

    st.caption(
        "The CSV file must contain all 30 measurement columns "
        "from the original dataset. Do not include the target column."
    )

    feature_names = feature_columns(full_data)

    uploaded_file = st.file_uploader(
        "Upload patient measurements (CSV)",
        type=["csv"],
        key="batch_csv_upload",
    )

    if uploaded_file is None:
        st.info("Upload a CSV file to begin batch prediction.")
        return

    try:
        uploaded_data = pd.read_csv(uploaded_file)

        results = predict_batch(
            trained_models[selected_model],
            uploaded_data,
            feature_names,
        )

    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Unable to process CSV file: {error}")
        return

    except Exception as error:
        st.error(f"An unexpected error occurred: {error}")
        return

    st.success(
        f"Successfully predicted {len(results)} patients."
    )

    st.subheader("Prediction Summary")

    total = len(results)
    malignant = int(
        (results["Prediction"] == "Malignant").sum()
    )
    benign = int(
        (results["Prediction"] == "Benign").sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Patients", total)
    col2.metric("Malignant Predictions", malignant)
    col3.metric("Benign Predictions", benign)

    st.subheader("Prediction Results")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True,
    )

    csv_data = results.to_csv(index=False).encode("utf-8")

    filename = (
        f"batch_predictions_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    st.download_button(
        label="Download Prediction Results (CSV)",
        data=csv_data,
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
        key="download_batch_results",
    )

    st.warning(
        "These predictions are for educational purposes only. "
        "They are not medical diagnoses or clinical risk estimates. "
        "Consult a qualified healthcare professional for medical advice."
    )
