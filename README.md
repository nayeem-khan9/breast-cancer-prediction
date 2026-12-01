# 🩺 Breast Cancer Prediction System

An interactive Machine Learning application that classifies breast tumors as **Malignant** or **Benign** using diagnostic measurements.

Built with Python, Scikit-learn, SHAP, and Streamlit.

## 🚀 Live Demo

[Open Breast Cancer Prediction System](https://breast-cancer-prediction-nayeem.streamlit.app/)

## 📌 Project Overview

This academic Machine Learning project uses the Wisconsin Breast Cancer Diagnostic Dataset to train, evaluate, and compare classification models.

The application combines individual predictions, batch CSV processing, explainable AI, model evaluation, and prediction history in one interface.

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

Three classification algorithms are implemented:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest

StandardScaler is used in the Logistic Regression and KNN pipelines. Random Forest uses unscaled features.

### Held-out Test Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 98.25% |
| KNN | 95.61% |
| Random Forest | 95.61% |

Logistic Regression is the default prediction model.

## ✨ Application Features

The application includes seven pages:

### 1. Home
- Project and dataset overview
- Model information
- Application dashboard

### 2. Prediction
- 30 diagnostic measurement inputs
- Model selection
- Tumor classification
- Class probabilities and prediction confidence

### 3. Batch Prediction
- Upload CSV files containing multiple samples
- Validate input columns and values
- Generate predictions for multiple records

### 4. Explainable AI
- SHAP-based model explanations
- Individual prediction explanations
- Global feature importance
- Mean absolute SHAP values

### 5. Model Comparison
- Compare the three trained models
- Accuracy, precision, recall, and F1-score
- Malignant recall and specificity
- ROC-AUC and Brier score

### 6. Model Evaluation
- Confusion matrix
- Classification report
- Model calibration curve

### 7. Prediction History
- View recorded predictions
- Filter prediction records
- Download filtered history as CSV
- Clear prediction history

## 🔬 Advanced Machine Learning

### Cross-Validation
- Stratified 5-Fold Cross-Validation
- Evaluate model performance across multiple folds

### Hyperparameter Tuning
- GridSearchCV
- Separate parameter grids for three models
- Model selection based on malignant recall

### Probability Evaluation
- ROC-AUC
- Brier Score
- Calibration Curve

The held-out test set remains separate from the hyperparameter tuning process.

## 🧪 Automated Testing

The project includes 27 automated tests using Pytest.

Test coverage includes:
- Model pipeline configuration
- Prediction functionality
- Batch prediction and input validation
- Evaluation metrics
- SHAP explanations
- Hyperparameter tuning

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
- SHAP
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- Pytest

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/nayeem-khan9/breast-cancer-prediction.git
cd breast-cancer-prediction
pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
streamlit run app.py
```


## 📓 Jupyter Notebook

The `breast_cancer_analysis.ipynb` notebook contains the exploratory data analysis, preprocessing, model training, and evaluation workflow.

## ⚠️ Disclaimer

This application is developed strictly for educational and academic purposes. Its predictions are not medical diagnoses and must not replace professional medical advice.

---

**Developed by [Nayeem Khan](https://github.com/nayeem-khan9)**
