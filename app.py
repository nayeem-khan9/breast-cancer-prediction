
import streamlit as st

from components.theme import apply_theme
from ml.predict import load_datasets, load_models
from pages.batch_prediction import render_batch_prediction
from pages.comparison import render_comparison
from pages.evaluation import render_evaluation
from pages.explainability import render_explainability
from pages.history import render_history
from pages.home import render_home
from pages.prediction import render_prediction


st.set_page_config(
    page_title="Breast Cancer Prediction System",
    page_icon="🎗️",
    layout="wide",
)


@st.cache_resource
def cached_models():
    return load_models()


@st.cache_data
def cached_datasets():
    return load_datasets()


if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "confirm_clear_history" not in st.session_state:
    st.session_state.confirm_clear_history = False

if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Light"

apply_theme()

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Home",
        "Prediction",
        "Batch Prediction",
        "Explainable AI",
        "Model Comparison",
        "Model Evaluation",
        "Prediction History",
    ],
)

trained_models = cached_models()
full_data, test_data = cached_datasets()

if page == "Home":
    render_home(full_data, test_data, trained_models)

elif page == "Prediction":
    render_prediction(full_data, trained_models)

elif page == "Batch Prediction":
    render_batch_prediction(full_data, trained_models)

elif page == "Explainable AI":
    render_explainability(full_data, trained_models)

elif page == "Model Comparison":
    render_comparison(test_data, trained_models)

elif page == "Model Evaluation":
    render_evaluation(test_data, trained_models)

elif page == "Prediction History":
    render_history()
