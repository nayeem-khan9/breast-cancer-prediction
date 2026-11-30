
# 🩺 Breast Cancer Prediction System

An interactive Machine Learning application for classifying breast tumors as **Malignant** or **Benign** using diagnostic measurements.

Built with Python, Scikit-learn, and Streamlit.

## 📌 Project Overview

This academic Machine Learning project explores, trains, evaluates, and compares three classification algorithms using the Wisconsin Breast Cancer Diagnostic Dataset.

The application provides an interactive interface for making predictions and understanding model performance through multiple evaluation metrics and visualizations.

## 📊 Dataset

**Wisconsin Breast Cancer Diagnostic Dataset**

| Description | Value |
|---|---:|
| Total Samples | 569 |
| Diagnostic Features | 30 |
| Training Samples | 455 |
| Testing Samples | 114 |
| Target Classes | Malignant / Benign |

The dataset is divided into training and testing sets using a stratified 80/20 split.

## 🤖 Machine Learning Models

Three classification pipelines are implemented:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest

StandardScaler is included in the Logistic Regression and KNN pipelines. Random Forest uses unscaled features.

### Held-out Test Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 98.25% |
| KNN | 95.61% |
| Random Forest | 95.61% |

Logistic Regression is the default prediction model.

## ✨ Application Features

### Interactive Dashboard
- Dataset and model overview
- Light and Dark themes

### Breast Cancer Prediction
- 30 diagnostic feature inputs
- Model selection
- Input validation
- Predicted classification
- Class probabilities and prediction confidence

### Model Comparison
- Accuracy
- Precision
- Recall
- F1-Score
- Malignant Recall
- Specificity
- ROC-AUC
- Brier Score
- False Negatives

### Model Evaluation
- Confusion Matrix
- Classification Report
- Model Calibration Curve

### Prediction History
- Prediction records
- Filter by model and prediction class
- Download filtered history as CSV
- Clear prediction history

## 🔬 Advanced Machine Learning

### Cross-Validation
- Stratified 5-Fold Cross-Validation
- Consistent evaluation across different data folds

### Hyperparameter Tuning
- GridSearchCV
- Separate parameter grids for all three models
- Model selection based on malignant recall

### Probability Evaluation
- ROC-AUC
- Brier Score
- Calibration Curve

The final test set remains separate from the hyperparameter tuning process.

## 🧪 Automated Testing

The project includes automated tests using Pytest.

Tests cover:
- Model pipeline configuration
- Model prediction
- Input validation
- Evaluation metrics
- Calibration data
- Hyperparameter tuning
- Saved model consistency

Run the tests:

```bash
pytest -v
```

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- Pytest

## 📂 Project Structure

```text
breast-cancer-prediction/
│
├── app.py
├── README.md
├── requirements.txt
├── pytest.ini
├── breast_cancer_analysis.ipynb
│
├── components/
│   └── theme.py
│
├── pages/
│   ├── home.py
│   ├── prediction.py
│   ├── comparison.py
│   ├── evaluation.py
│   └── history.py
│
├── ml/
│   ├── config.py
│   ├── pipelines.py
│   ├── predict.py
│   ├── evaluate.py
│   └── tuning.py
│
├── tests/
│   ├── test_evaluate.py
│   ├── test_pipelines.py
│   ├── test_predict.py
│   └── test_tuning.py
│
├── data/
│   ├── breast_cancer.csv
│   └── test_data.csv
│
└── models/
    ├── logistic_model.pkl
    ├── knn_model.pkl
    └── random_forest_model.pkl
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone git@github.com:nayeem-khan9/breast-cancer-prediction.git
```

### 2. Navigate to the project directory

```bash
cd breast-cancer-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
streamlit run app.py
```

## 🧪 Run Automated Tests

```bash
pytest -v
```

## 📓 Jupyter Notebook

The `breast_cancer_analysis.ipynb` notebook contains the exploratory data analysis, preprocessing, model training, and evaluation workflow.

## ⚠️ Disclaimer

This application is developed strictly for educational and academic purposes. Its predictions and probability estimates are not medical diagnoses and must not be used as a substitute for professional medical advice.

---

**Developed by [Nayeem Khan](https://github.com/nayeem-khan9)**
