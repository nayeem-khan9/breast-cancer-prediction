
import numpy as np
import pandas as pd

from ml.config import CLASS_LABELS
from ml.predict import prepare_input


def predict_batch(model, uploaded_data, columns):
    """
    Validate uploaded patient measurements and predict
    all patients in a batch.
    """

    if not isinstance(uploaded_data, pd.DataFrame):
        raise ValueError("Uploaded data must be a CSV dataframe.")

    if uploaded_data.empty:
        raise ValueError("The uploaded CSV file is empty.")

    if uploaded_data.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")

    missing = [
        column for column in columns
        if column not in uploaded_data.columns
    ]

    extra = [
        column for column in uploaded_data.columns
        if column not in columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if extra:
        raise ValueError(
            f"Unexpected columns found: {extra}"
        )

    features = prepare_input(uploaded_data, columns)

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)

    class_ids = [int(value) for value in model.classes_]

    results = pd.DataFrame({
        "Patient ID": [
            f"Patient {index + 1}"
            for index in range(len(features))
        ],
        "Prediction": [
            CLASS_LABELS[int(value)]
            for value in predictions
        ],
        "Highest Class Probability (%)": (
            probabilities.max(axis=1) * 100
        ).round(2),
        "Malignant Probability (%)": [
            probabilities[index, class_ids.index(0)] * 100
            for index in range(len(features))
        ],
        "Benign Probability (%)": [
            probabilities[index, class_ids.index(1)] * 100
            for index in range(len(features))
        ],
    })

    return results.round(2)
