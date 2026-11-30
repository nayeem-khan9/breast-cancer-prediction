
import streamlit as st

from ml.evaluate import compare_models, split_features_and_target


def render_home(full_data, test_data, trained_models):

    st.title("🎗️ Breast Cancer Prediction System")

    st.write(
        "A Machine Learning Based Application "
        "for Breast Cancer Prediction."
    )

    st.divider()

    # -------------------------------------------------
    # DATASET INFORMATION
    # -------------------------------------------------

    total_samples = len(full_data)
    testing_samples = len(test_data)
    training_samples = total_samples - testing_samples

    features, target = split_features_and_target(test_data)

    comparison_df = compare_models(
        trained_models,
        features,
        target,
    )

    # -------------------------------------------------
    # DASHBOARD STATISTICS
    # -------------------------------------------------

    st.subheader("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
            <div class="dashboard-card" style="
                background-color:#E8F1FC;
                padding:20px;
                border-radius:12px;
                border-left:5px solid #2878C8;
            ">
                <p style="color:#345678; margin:0;">
                    Total Samples
                </p>
                <h2 style="color:#174477; margin:5px 0;">
                    {total_samples}
                </h2>
                <p style="color:#567; margin:0;">
                    Dataset Records
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="dashboard-card" style="
                background-color:#E8F5EC;
                padding:20px;
                border-radius:12px;
                border-left:5px solid #299653;
            ">
                <p style="color:#345678; margin:0;">
                    Trained Models
                </p>
                <h2 style="color:#176B39; margin:5px 0;">
                    {len(trained_models)}
                </h2>
                <p style="color:#567; margin:0;">
                    ML Algorithms
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="dashboard-card" style="
                background-color:#FFF4E5;
                padding:20px;
                border-radius:12px;
                border-left:5px solid #E89B28;
            ">
                <p style="color:#76501C; margin:0;">
                    Training Samples
                </p>
                <h2 style="color:#A66308; margin:5px 0;">
                    {training_samples}
                </h2>
                <p style="color:#76501C; margin:0;">
                    Training Dataset
                </p>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="dashboard-card" style="
                background-color:#F1EAFE;
                padding:20px;
                border-radius:12px;
                border-left:5px solid #8655C7;
            ">
                <p style="color:#59417C; margin:0;">
                    Testing Samples
                </p>
                <h2 style="color:#6236A0; margin:5px 0;">
                    {testing_samples}
                </h2>
                <p style="color:#59417C; margin:0;">
                    Testing Dataset
                </p>
            </div>
        """, unsafe_allow_html=True)

    st.divider()

    # -------------------------------------------------
    # MODEL OVERVIEW
    # -------------------------------------------------

    st.subheader("🤖 Model Overview")

    model_col1, model_col2, model_col3 = st.columns(3)

    model_cards = [
        (
            "Logistic Regression",
            "Linear Classification Algorithm",
            "#2878C8",
        ),
        (
            "K-Nearest Neighbors",
            "Distance-Based Classification",
            "#299653",
        ),
        (
            "Random Forest",
            "Ensemble Learning Algorithm",
            "#8655C7",
        ),
    ]

    for col, (name, description, color) in zip(
        [model_col1, model_col2, model_col3],
        model_cards,
    ):

        with col:
            st.markdown(f"""
                <div class="dashboard-card" style="
                    background-color:#FFFFFF;
                    padding:22px;
                    border-radius:12px;
                    border:1px solid #E0E5EB;
                    border-top:5px solid {color};
                    min-height:135px;
                ">
                    <h4 style="color:#263445; margin-top:0;">
                        {name}
                    </h4>
                    <p style="color:#667085; margin-bottom:0;">
                        {description}
                    </p>
                </div>
            """, unsafe_allow_html=True)

    st.divider()

    # -------------------------------------------------
    # MODEL PERFORMANCE HIGHLIGHTS
    # -------------------------------------------------

    st.subheader("🏆 Model Performance Highlights")

    highest_accuracy = comparison_df.loc[
        comparison_df["Accuracy"].idxmax()
    ]

    highest_malignant_recall = comparison_df.loc[
        comparison_df["Malignant Recall"].idxmax()
    ]

    lowest_false_negatives = comparison_df.loc[
        comparison_df["False Negatives"].idxmin()
    ]

    highlight_col1, highlight_col2, highlight_col3 = st.columns(3)

    with highlight_col1:
        st.metric(
            "Highest Accuracy",
            f"{highest_accuracy['Accuracy']:.2f}%",
        )
        st.caption(highest_accuracy["Model"])

    with highlight_col2:
        st.metric(
            "Highest Malignant Recall",
            f"{highest_malignant_recall['Malignant Recall']:.2f}%",
        )
        st.caption(highest_malignant_recall["Model"])

    with highlight_col3:
        st.metric(
            "Lowest False Negatives",
            int(lowest_false_negatives["False Negatives"]),
        )
        st.caption(lowest_false_negatives["Model"])

    st.caption(
        "These highlights represent different evaluation criteria. "
        "They do not establish clinical superiority or medical reliability."
    )

    st.divider()

    # -------------------------------------------------
    # PREDICTION ACTIVITY
    # -------------------------------------------------

    st.subheader("📋 Prediction Activity")

    history = st.session_state.prediction_history

    total_predictions = len(history)

    malignant_count = sum(
        1 for record in history
        if record["Prediction"] == "Malignant"
    )

    benign_count = sum(
        1 for record in history
        if record["Prediction"] == "Benign"
    )

    activity_col1, activity_col2, activity_col3 = st.columns(3)

    activity_col1.metric(
        "Total Predictions",
        total_predictions,
    )

    activity_col2.metric(
        "Malignant Results",
        malignant_count,
    )

    activity_col3.metric(
        "Benign Results",
        benign_count,
    )

    st.divider()

    # -------------------------------------------------
    # MODEL PERFORMANCE COMPARISON
    # -------------------------------------------------

    st.subheader("📈 Model Performance Comparison")

    percentage_metrics = [
        "Accuracy",
        "Malignant Recall",
    ]

    accuracy_df = (
        comparison_df
        .set_index("Model")[percentage_metrics]
    )

    chart_col, table_col = st.columns([2, 1])

    with chart_col:
        st.bar_chart(
            accuracy_df,
            y_label="Performance (%)",
            height=350,
        )

    with table_col:
        st.markdown("#### Accuracy Details")

        for _, row in comparison_df.iterrows():

            st.write(f"**{row['Model']}**")

            st.progress(
                min(row["Accuracy"] / 100, 1.0)
            )

            st.caption(
                f"Accuracy: {row['Accuracy']:.2f}%"
                f" | Malignant Recall: "
                f"{row['Malignant Recall']:.2f}%"
                f" | False Negatives: "
                f"{int(row['False Negatives'])}"
            )

    st.divider()

    # -------------------------------------------------
    # EDUCATIONAL DISCLAIMER
    # -------------------------------------------------

    st.info(
        "This application is developed for educational purposes only. "
        "It is not a medical diagnostic tool."
    )

    # -------------------------------------------------
    # DASHBOARD FOOTER
    # -------------------------------------------------

    st.divider()

    st.markdown(
        """
        <div style="text-align:center; padding:15px; color:#7A869A;">
            <p style="margin:0;">
                Breast Cancer Prediction System
            </p>
            <p style="margin:5px 0 0; font-size:13px;">
                Developed using Python, Streamlit and Machine Learning
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
