import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.config import CLASS_LABELS, TARGET_COLUMN


def split_features_and_target(test_data):
    features = test_data.drop(columns=TARGET_COLUMN)
    target = test_data[TARGET_COLUMN]
    return features, target


def accuracy_by_model(models, features, target):
    scores = {}

    for name, model in models.items():
        predictions = model.predict(features)
        scores[name] = float(accuracy_score(target, predictions) * 100)

    return scores


def compare_models(models, features, target):
    """Compare classification, malignant detection and probability metrics."""

    rows = []

    for name, model in models.items():

        predictions = model.predict(features)

        matrix = confusion_matrix(
            target,
            predictions,
            labels=[0, 1],
        )

        false_negatives = int(matrix[0, 1])

        malignant_recall = recall_score(
            target,
            predictions,
            pos_label=0,
            zero_division=0,
        ) * 100

        specificity = (
            matrix[1, 1] / matrix[1].sum() * 100
            if matrix[1].sum() > 0
            else 0.0
        )

        roc_auc = float("nan")
        brier_score = float("nan")

        if hasattr(model, "predict_proba"):

            probabilities = np.asarray(model.predict_proba(features))
            classes = list(getattr(model, "classes_", [0, 1]))

            if 0 in classes:
                malignant_index = classes.index(0)
                malignant_probabilities = probabilities[:, malignant_index]

                malignant_target = (target == 0).astype(int)

                if malignant_target.nunique() == 2:
                    roc_auc = float(
                        roc_auc_score(
                            malignant_target,
                            malignant_probabilities,
                        )
                    )

                brier_score = float(
                    brier_score_loss(
                        malignant_target,
                        malignant_probabilities,
                    )
                )

        rows.append({
            "Model": name,

            "Accuracy": accuracy_score(
                target, predictions
            ) * 100,

            "Precision": precision_score(
                target,
                predictions,
                average="weighted",
                zero_division=0,
            ) * 100,

            "Recall": recall_score(
                target,
                predictions,
                average="weighted",
                zero_division=0,
            ) * 100,

            "F1-Score": f1_score(
                target,
                predictions,
                average="weighted",
                zero_division=0,
            ) * 100,

            "Malignant Recall": malignant_recall,
            "Specificity (%)": specificity,
            "ROC-AUC": roc_auc,
            "Brier Score": brier_score,
            "False Negatives": false_negatives,
        })

    return pd.DataFrame(rows)


def confusion_frame(target, predictions):

    matrix = confusion_matrix(
        target,
        predictions,
        labels=[0, 1],
    )

    labels = [
        CLASS_LABELS[0],
        CLASS_LABELS[1],
    ]

    return pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels],
    )


def classification_frame(target, predictions):

    report = classification_report(
        target,
        predictions,
        labels=[0, 1],
        target_names=[
            CLASS_LABELS[0],
            CLASS_LABELS[1],
        ],
        output_dict=True,
        zero_division=0,
    )

    return pd.DataFrame(report).transpose()


def calibration_frame(model, features, target, n_bins=10):
    """Return predicted probability and observed frequency for malignancy."""

    from sklearn.calibration import calibration_curve

    if not hasattr(model, "predict_proba"):
        raise ValueError("This model does not support probability predictions.")

    probabilities = model.predict_proba(features)
    probabilities = np.asarray(probabilities)

    classes = list(getattr(model, "classes_", [0, 1]))

    if 0 not in classes:
        raise ValueError("Malignant class (0) is not available.")

    malignant_index = classes.index(0)
    malignant_probabilities = probabilities[:, malignant_index]

    malignant_target = (target == 0).astype(int)

    fraction_positive, mean_predicted = calibration_curve(
        malignant_target,
        malignant_probabilities,
        n_bins=n_bins,
        strategy="uniform",
    )

    return pd.DataFrame({
        "Mean Predicted Probability": mean_predicted,
        "Observed Malignant Frequency": fraction_positive,
    })
