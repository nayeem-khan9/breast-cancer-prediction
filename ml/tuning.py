
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
)

from ml.config import RANDOM_STATE
from ml.pipelines import (
    PIPELINE_BUILDERS,
    split_dataset,
)


# -------------------------------------------------
# CROSS-VALIDATION SETTINGS
# -------------------------------------------------

CV_SPLITS = 5


# -------------------------------------------------
# HYPERPARAMETER SEARCH SPACES
# -------------------------------------------------

PARAMETER_GRIDS = {
    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
    },

    "KNN": {
        "classifier__n_neighbors": [3, 5, 7, 9, 11],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2],
    },

    "Random Forest": {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2],
    },
}


# -------------------------------------------------
# MODEL TUNING
# -------------------------------------------------

def tune_models(dataframe, cv_splits=CV_SPLITS, n_jobs=-1):
    """
    Tune models using stratified cross-validation.

    Only training data is used during tuning.
    The final test split remains untouched.
    """

    x_train, x_test, y_train, y_test = split_dataset(dataframe)

    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "malignant_recall": make_scorer(
            recall_score,
            pos_label=0,
            zero_division=0,
        ),
        "accuracy": make_scorer(accuracy_score),
        "precision": make_scorer(
            precision_score,
            average="weighted",
            zero_division=0,
        ),
        "recall": make_scorer(
            recall_score,
            average="weighted",
            zero_division=0,
        ),
        "f1": make_scorer(
            f1_score,
            average="weighted",
            zero_division=0,
        ),
    }

    best_models = {}
    results = []

    for name, builder in PIPELINE_BUILDERS.items():

        search = GridSearchCV(
            estimator=builder(),
            param_grid=PARAMETER_GRIDS[name],
            scoring=scoring,
            refit="malignant_recall",
            cv=cv,
            n_jobs=n_jobs,
            return_train_score=False,
        )

        search.fit(x_train, y_train)

        best_models[name] = search.best_estimator_

        best_index = search.best_index_
        cv_results = search.cv_results_

        results.append({
            "Model": name,
            "Best Parameters": search.best_params_,
            "CV Accuracy (%)": (
                cv_results["mean_test_accuracy"][best_index] * 100
            ),
            "CV Precision (%)": (
                cv_results["mean_test_precision"][best_index] * 100
            ),
            "CV Recall (%)": (
                cv_results["mean_test_recall"][best_index] * 100
            ),
            "CV F1-Score (%)": (
                cv_results["mean_test_f1"][best_index] * 100
            ),
            "CV Malignant Recall (%)": (
                cv_results["mean_test_malignant_recall"][best_index] * 100
            ),
        })

    results_df = pd.DataFrame(results)

    return best_models, results_df, x_test, y_test

