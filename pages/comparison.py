import streamlit as st

from ml.evaluate import compare_models, split_features_and_target


def render_comparison(test_data, trained_models):

    st.title("📊 Model Comparison")

    st.write(
        "Compare the performance of the three trained Machine Learning models."
    )

    st.divider()

    features, target = split_features_and_target(test_data)
    comparison_df = compare_models(trained_models, features, target)

    # -------------------------------------------------
    # PERFORMANCE COMPARISON CHART
    # -------------------------------------------------

    st.subheader("📈 Performance Comparison Chart")

    percentage_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Malignant Recall",
    ]

    chart_df = (
        comparison_df
        .set_index("Model")[percentage_metrics]
    )

    st.bar_chart(
        chart_df,
        y_label="Performance (%)",
        height=400,
    )

    st.divider()

    # -------------------------------------------------
    # PERFORMANCE TABLE
    # -------------------------------------------------

    st.subheader("📋 Model Performance Table")

    def style_performance_rows(row):

        if row.name == 0:
            background = "#EAF3FB"

        elif row.name == 1:
            background = "#C9DDF0"

        else:
            background = "#EAF3FB"

        return [
            (
                "background-color: #000000; color: #FFFFFF; font-weight: bold;"
                if col == "Model"
                else f"background-color: {background}; color: #202938;"
            )
            for col in row.index
        ]

    styled_table = (
        comparison_df.style
        .format({
            "Accuracy": "{:.2f}%",
            "Precision": "{:.2f}%",
            "Recall": "{:.2f}%",
            "F1-Score": "{:.2f}%",
            "Malignant Recall": "{:.2f}%",
            "False Negatives": "{:.0f}",
        })
        .apply(
            style_performance_rows,
            axis=1,
        )
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#DCE8F5"),
                    ("color", "#17365D"),
                    ("font-weight", "bold"),
                    ("text-align", "center"),
                    ("padding", "12px"),
                ],
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "12px"),
                    ("border", "1px solid #D1DCE8"),
                ],
            },
        ])
    )

    st.dataframe(
        styled_table,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "All metrics are calculated using the held-out test dataset. "
        "Precision, Recall and F1-Score use weighted averaging. "
        "Malignant Recall measures how many actual malignant cases "
        "were correctly identified. False Negatives count actual "
        "malignant cases incorrectly predicted as benign."
    )
