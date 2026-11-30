
import streamlit as st


def apply_theme():
    """Apply the sidebar light/dark override and return the selected theme."""

    st.sidebar.subheader("🎨 Appearance")

    theme = st.sidebar.radio(
        "Choose Theme",
        ["Light", "Dark"],
        horizontal=True,
        key="app_theme",
    )

    if theme == "Dark":
        theme_css = """
        <style>
            :root {
                --background-color: #111827 !important;
                --secondary-background-color: #1F2937 !important;
                --text-color: #F3F4F6 !important;
                --primary-color: #60A5FA !important;
            }

            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {
                background-color: #111827 !important;
                color: #F3F4F6 !important;
            }

            [data-testid="stSidebar"] {
                background-color: #1F2937 !important;
            }

            [data-testid="stSidebar"] * {
                color: #F3F4F6;
            }

            .stMarkdown, .stText, label, p, li,
            h1, h2, h3, h4, h5, h6,
            [data-testid="stCaptionContainer"] {
                color: #F3F4F6;
            }

            input, textarea, [data-baseweb="select"] > div {
                background-color: #273449 !important;
                color: #FFFFFF !important;
                -webkit-text-fill-color: #FFFFFF !important;
                border-color: #52647D !important;
            }

            div[data-testid="stNumberInput"] input {
                background-color: #273449 !important;
                color: #FFFFFF !important;
                -webkit-text-fill-color: #FFFFFF !important;
                border: 1px solid #52647D !important;
            }

            button[kind="primary"],
            div[data-testid="stFormSubmitButton"] button {
                background-color: #2563EB !important;
                color: #FFFFFF !important;
                border-color: #2563EB !important;
            }

            [data-testid="stDataFrame"],
            [data-testid="stTable"] {
                background-color: #1F2937 !important;
            }

            .dashboard-card {
                background-color: #1F2937 !important;
                color: #F3F4F6 !important;
                border-color: #475569 !important;
            }

            .dashboard-card p,
            .dashboard-card h2,
            .dashboard-card h4 {
                color: #F3F4F6 !important;
                -webkit-text-fill-color: #F3F4F6 !important;
            }

            hr {
                border-color: #475569 !important;
            }
        </style>
        """

    else:
        theme_css = """
        <style>
            :root {
                --background-color: #F5F8FC !important;
                --secondary-background-color: #FFFFFF !important;
                --text-color: #243247 !important;
                --primary-color: #2563EB !important;
            }

            /* Main Background */

            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {
                background-color: #F5F8FC !important;
                color: #243247 !important;
            }

            [data-testid="stHeader"] {
                background-color: #F5F8FC !important;
            }

            /* Sidebar */

            [data-testid="stSidebar"] {
                background-color: #EAF0F8 !important;
                border-right: 1px solid #D7E1EF !important;
            }

            [data-testid="stSidebar"] * {
                color: #243247 !important;
                -webkit-text-fill-color: #243247 !important;
            }

            /* Main Text */

            [data-testid="stAppViewContainer"] h1,
            [data-testid="stAppViewContainer"] h2,
            [data-testid="stAppViewContainer"] h3,
            [data-testid="stAppViewContainer"] h4,
            [data-testid="stAppViewContainer"] h5,
            [data-testid="stAppViewContainer"] h6,
            [data-testid="stAppViewContainer"] p,
            [data-testid="stAppViewContainer"] li,
            [data-testid="stAppViewContainer"] label,
            [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
            [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
            [data-testid="stAppViewContainer"] [data-testid="stMetricLabel"],
            [data-testid="stAppViewContainer"] [data-testid="stMetricValue"] {
                color: #243247 !important;
                -webkit-text-fill-color: #243247 !important;
            }

            /* Prediction Form */

            div[data-testid="stForm"] {
                background-color: #FFFFFF !important;
                border: 1px solid #DCE5F0 !important;
                border-radius: 14px !important;
                padding: 24px !important;
                box-shadow: 0 2px 10px rgba(31, 55, 85, 0.04) !important;
            }

            /* Input Fields */

            div[data-testid="stNumberInput"] input,
            input,
            textarea {
                background-color: #FFFFFF !important;
                color: #243247 !important;
                -webkit-text-fill-color: #243247 !important;
                border: 1px solid #C9D5E4 !important;
                border-radius: 8px !important;
            }

            div[data-testid="stNumberInput"] input:focus,
            input:focus,
            textarea:focus {
                border-color: #3978D5 !important;
                box-shadow: 0 0 0 1px #3978D5 !important;
            }

            /* Number Input Controls */

            div[data-testid="stNumberInput"] button {
                background-color: #EDF2F8 !important;
                color: #334A67 !important;
                border-color: #D3DEEB !important;
            }

            div[data-testid="stNumberInput"] button svg {
                color: #334A67 !important;
                fill: #334A67 !important;
                stroke: #334A67 !important;
            }

            div[data-testid="stNumberInput"] button:hover {
                background-color: #DCE8F6 !important;
            }

            /* Select Boxes */

            [data-baseweb="select"] > div {
                background-color: #FFFFFF !important;
                color: #243247 !important;
                border-color: #C9D5E4 !important;
            }

            [data-baseweb="select"] *,
            [role="listbox"] *,
            [role="option"] {
                color: #243247 !important;
                -webkit-text-fill-color: #243247 !important;
            }

            /* History Filter Dropdowns */

            [data-testid="stSelectbox"] [data-baseweb="select"] > div {
                background-color: #FFFFFF !important;
                border: 1px solid #C9D5E4 !important;
            }

            [data-testid="stSelectbox"] [data-baseweb="select"] * {
                color: #243247 !important;
                -webkit-text-fill-color: #243247 !important;
            }

            [data-baseweb="popover"],
            [data-baseweb="popover"] ul,
            [role="listbox"] {
                background-color: #FFFFFF !important;
            }

            [role="option"] {
                background-color: #FFFFFF !important;
                color: #243247 !important;
                -webkit-text-fill-color: #243247 !important;
            }

            [role="option"]:hover {
                background-color: #EAF1FB !important;
            }

            [role="option"][aria-selected="true"] {
                background-color: #DCE9FA !important;
                color: #1D4ED8 !important;
                -webkit-text-fill-color: #1D4ED8 !important;
            }

            /* Radio Buttons and Segmented Controls */

            [data-testid="stRadio"] label,
            [data-testid="stRadio"] p {
                color: #243247 !important;
            }

            [data-testid="stRadio"] [aria-checked="true"] {
                border-color: #2563EB !important;
            }

            /* Buttons */

            [data-testid="stAppViewContainer"] button {
                color: #334A67 !important;
                border-radius: 8px !important;
            }

            [data-testid="stAppViewContainer"] button[kind="primary"],
            [data-testid="stAppViewContainer"] div[data-testid="stFormSubmitButton"] button {
                background-color: #2563EB !important;
                color: #FFFFFF !important;
                -webkit-text-fill-color: #FFFFFF !important;
                border: 1px solid #2563EB !important;
            }

            [data-testid="stAppViewContainer"] button[kind="primary"]:hover,
            [data-testid="stAppViewContainer"] div[data-testid="stFormSubmitButton"] button:hover {
                background-color: #1D4ED8 !important;
                border-color: #1D4ED8 !important;
            }

            /* Dashboard Cards */

            .dashboard-card {
                border-color: #DCE5F0 !important;
                box-shadow: 0 2px 8px rgba(31, 55, 85, 0.04) !important;
            }

            /* Download History Button */

            [data-testid="stDownloadButton"] button {
                background-color: #2563EB !important;
                color: #FFFFFF !important;
                -webkit-text-fill-color: #FFFFFF !important;
                border: 1px solid #2563EB !important;
                border-radius: 8px !important;
            }

            [data-testid="stDownloadButton"] button * {
                color: #FFFFFF !important;
                -webkit-text-fill-color: #FFFFFF !important;
                fill: #FFFFFF !important;
            }

            [data-testid="stDownloadButton"] button:hover {
                background-color: #1D4ED8 !important;
                border-color: #1D4ED8 !important;
            }

            /* Clear History Button */

            .st-key-clear_history_button button {
                background-color: #2563EB !important;
                color: #FFFFFF !important;
                -webkit-text-fill-color: #FFFFFF !important;
                border: 1px solid #2563EB !important;
                border-radius: 8px !important;
            }

            .st-key-clear_history_button button * {
                color: #FFFFFF !important;
                -webkit-text-fill-color: #FFFFFF !important;
                fill: #FFFFFF !important;
            }

            .st-key-clear_history_button button:hover {
                background-color: #1D4ED8 !important;
                border-color: #1D4ED8 !important;
            }

            /* Data Tables */

            [data-testid="stDataFrame"],
            [data-testid="stTable"] {
                background-color: #FFFFFF !important;
                color: #243247 !important;
                border: 1px solid #DCE5F0 !important;
            }

            [data-testid="stDataFrame"] *,
            [data-testid="stTable"] *,
            [role="grid"] *,
            [role="table"] * {
                color: #243247 !important;
                -webkit-text-fill-color: #243247 !important;
            }

            /* Alerts */

            [data-testid="stAlert"] p,
            [data-testid="stAlert"] span {
                color: #243247 !important;
                -webkit-text-fill-color: #243247 !important;
            }

            /* Dividers */

            hr {
                border-color: #DCE5F0 !important;
            }

            /* Sidebar Expand Icon */

            [data-testid="stExpandSidebarButton"] span[data-testid="stIconMaterial"] {
                color: #243247 !important;
            }
        </style>
        """

    st.markdown(theme_css, unsafe_allow_html=True)
    return theme
