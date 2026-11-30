import joblib
import numpy as np
import pandas as pd

from ml.config import (
    CLASS_LABELS,
    DATA_PATH,
    DEFAULT_MODEL,
    MODEL_FILES,
    MODELS_DIR,
    TARGET_COLUMN,
    TEST_DATA_PATH,
)


def load_datasets(
    data_path=DATA_PATH,
    test_path=TEST_DATA_PATH,
):
    full_data = pd.read_csv(data_path)
    test_data = pd.read_csv(test_path)
    return full_data, test_data


def feature_columns(dataframe):
    return [column for column in dataframe.columns if column != TARGET_COLUMN]


def load_models(models_dir=MODELS_DIR):
    models = {}

    for name, filename in MODEL_FILES.items():
        path = models_dir / filename
        models[name] = joblib.load(path)

    return models


def prepare_input(patient_data, columns):
    """Return one row of measurements in training-column order."""
    if isinstance(patient_data, pd.DataFrame):
        frame = patient_data.copy()
    elif isinstance(patient_data, dict):
        frame = pd.DataFrame([patient_data])
    else:
        values = list(patient_data)
        if len(values) != len(columns):
            raise ValueError(
                f"Expected {len(columns)} measurements, received {len(values)}."
            )
        frame = pd.DataFrame([values], columns=columns)

    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing measurements: {missing}")

    frame = frame.loc[:, columns]

    try:
        frame = frame.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as error:
        raise ValueError("All measurements must be numeric.") from error

    values = frame.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("All measurements must be finite numbers.")

    return frame


def predict_tumor(model, patient_data, columns=None):
    """Classify one tumor and return both class probabilities."""
    if columns is None:
        if isinstance(patient_data, pd.DataFrame):
            columns = list(patient_data.columns)
        elif isinstance(patient_data, dict):
            columns = list(patient_data)
        else:
            raise ValueError("Feature names are required for a list of values.")

    features = prepare_input(patient_data, columns)
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    class_ids = [int(class_id) for class_id in model.classes_]
    probability_by_label = {
        CLASS_LABELS[class_id]: float(probabilities[index])
        for index, class_id in enumerate(class_ids)
    }

    return {
        "prediction": prediction,
        "label": CLASS_LABELS[prediction],
        "confidence": round(max(probability_by_label.values()) * 100, 2),
        "probabilities": probability_by_label,
    }


def default_model_name():
    return DEFAULT_MODEL
