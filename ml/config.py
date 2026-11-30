from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "breast_cancer.csv"
TEST_DATA_PATH = ROOT_DIR / "data" / "test_data.csv"
MODELS_DIR = ROOT_DIR / "models"

TARGET_COLUMN = "target"

CLASS_LABELS = {
    0: "Malignant",
    1: "Benign",
}

MODEL_FILES = {
    "Logistic Regression": "logistic_model.pkl",
    "KNN": "knn_model.pkl",
    "Random Forest": "random_forest_model.pkl",
}

MODEL_NAMES = list(MODEL_FILES)
DEFAULT_MODEL = "Logistic Regression"

TEST_SIZE = 0.20
RANDOM_STATE = 42
