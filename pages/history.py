
import pandas as pd
import streamlit as st


def render_history():

    st.title("📋 Prediction History")

    st.write(
        "View, filter, and manage your previous prediction records."
    )

    st.divider()

    history = st.session_state.prediction_history

    # -------------------------------------------------
    # EMPTY HISTORY
    # -------------------------------------------------

    if not history:

        st.info("No prediction history available yet.")
        return

    history_df = pd.DataFrame(history)

    # -------------------------------------------------
    # SUMMARY METRICS
    # -------------------------------------------------

    total_predictions = len(history_df)

    malignant_count = (
        history_df["Prediction"] == "Malignant"
    ).sum()

    benign_count = (
        history_df["Prediction"] == "Benign"
    ).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total_predictions)
    col2.metric("Malignant", int(malignant_count))
    col3.metric("Benign", int(benign_count))

    st.divider()

    # -------------------------------------------------
    # FILTER HISTORY
    # -------------------------------------------------

    st.subheader("Prediction Records")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        selected_model = st.selectbox(
            "Filter by Model",
            ["All Models"] + sorted(
                history_df["Model"].dropna().unique().tolist()
            ),
        )

    with filter_col2:

        selected_prediction = st.selectbox(
            "Filter by Prediction",
            ["All Results", "Malignant", "Benign"],
        )

    filtered_df = history_df.copy()

    if selected_model != "All Models":

        filtered_df = filtered_df[
            filtered_df["Model"] == selected_model
        ]

    if selected_prediction != "All Results":

        filtered_df = filtered_df[
            filtered_df["Prediction"] == selected_prediction
        ]

    st.caption(
        f"Showing {len(filtered_df)} of {total_predictions} records."
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
    )

    # -------------------------------------------------
    # DOWNLOAD HISTORY
    # -------------------------------------------------

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download Filtered History (CSV)",
        data=csv_data,
        file_name="prediction_history.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()

    # -------------------------------------------------
    # CLEAR HISTORY
    # -------------------------------------------------

    col1, col2 = st.columns([3, 1])

    with col1:

        st.caption(
            "You can permanently clear all prediction records "
            "from the current session."
        )

    with col2:

        if st.button(
            "🗑️ Clear History",
            type="primary",
            use_container_width=True,
            key="clear_history_button",
        ):

            st.session_state.confirm_clear_history = True

    # -------------------------------------------------
    # CLEAR HISTORY CONFIRMATION
    # -------------------------------------------------

    if st.session_state.confirm_clear_history:

        st.warning(
            "Are you sure you want to delete all prediction records?"
        )

        confirm_col, cancel_col = st.columns(2)

        with confirm_col:

            if st.button(
                "Yes, Clear History",
                type="primary",
            ):

                st.session_state.prediction_history = []
                st.session_state.confirm_clear_history = False

                st.rerun()

        with cancel_col:

            if st.button("Cancel"):

                st.session_state.confirm_clear_history = False

                st.rerun()
