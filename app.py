
"""Financial Fraud Detection - Streamlit Dashboard."""

import joblib
import pandas as pd
import streamlit as st

from src.data_loader import PROJECT_ROOT


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = PROJECT_ROOT / "models" / "fraud_detection_pipeline.joblib"


# ==================================================
# 2. CUSTOM STYLING
# ==================================================



st.markdown("""
<style>

    /* Main page */
    .stApp {
        background: #f4f7fb !important;
        color: #1e293b !important;
    }

    /* Main content */
    .main .block-container {
        max-width: 1400px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #142d4e !important;
    }

    /* Normal text */
    .stMarkdown p,
    .stMarkdown li,
    label,
    .stCaption {
        color: #334155 !important;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #ffffff !important;
        border: 1px solid #dbe3ee !important;
        padding: 20px !important;
        border-radius: 12px !important;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b !important;
    }

    div[data-testid="stMetricValue"] {
        color: #142d4e !important;
    }

    /* Input fields */
    div[data-baseweb="input"] input {
        background: #ffffff !important;
        color: #142d4e !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #142d4e !important;
    }

    /* Buttons */
    div.stButton > button,
    div.stDownloadButton > button {
        background: #142d4e !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background: #244c78 !important;
        color: #ffffff !important;
    }

    /* File uploader */
    div[data-testid="stFileUploader"] {
        background: #ffffff !important;
        border: 1px solid #dbe3ee !important;
        border-radius: 12px !important;
        padding: 15px !important;
    }

    /* Dataframe */
    div[data-testid="stDataFrame"] {
        background: #ffffff !important;
    }

</style>
""", unsafe_allow_html=True)



# ==================================================
# 3. DASHBOARD HEADER
# ==================================================

st.title("💳 Financial Fraud Detection")

st.markdown(
    """
    **Machine Learning | Transaction Risk Analysis | FinTech**

    Educational machine-learning demonstration using a
    historical anonymised dataset.
    """
)

st.divider()


# ==================================================
# 4. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_artifact():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


artifact = load_artifact()

if artifact is None:

    st.error(
        "Trained model not found. "
        "Run python -m src.train from the project folder."
    )

    st.stop()


pipeline = artifact["pipeline"]
threshold = float(artifact["threshold"])
feature_names = artifact["feature_names"]


# ==================================================
# 5. MODEL INFORMATION
# ==================================================

st.subheader("Model Overview")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Selected Model",
        str(artifact["model_name"]).replace("_", " ").title()
    )

with col2:
    st.metric(
        "Decision Threshold",
        f"{threshold:.4f}"
    )

st.info(
    "This tool is for learning and demonstration only. "
    "It is not a banking control, does not authorise payments, "
    "and must not be used to make real financial decisions."
)

st.divider()


# ==================================================
# 6. DASHBOARD TABS
# ==================================================

tab1, tab2 = st.tabs(
    ["🔍 Single Transaction", "📂 Batch CSV Prediction"]
)


# ==================================================
# TAB 1: SINGLE TRANSACTION PREDICTION
# ==================================================

with tab1:

    st.subheader("Single Transaction Analysis")

    st.write(
        "Enter transaction information to generate a prediction. "
        "The V1–V28 fields are anonymised PCA components."
    )

    with st.form("single_transaction"):

        col1, col2 = st.columns(2)

        with col1:
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=50.0,
                step=1.0
            )

        with col2:
            time_value = st.number_input(
                "Transaction Time (seconds)",
                min_value=0.0,
                value=0.0
            )

        with st.expander("Anonymised Features (V1–V28)"):

            v_values = {}
            cols = st.columns(4)

            for i in range(1, 29):

                with cols[(i - 1) % 4]:

                    v_values[f"V{i}"] = st.number_input(
                        f"V{i}",
                        value=0.0,
                        format="%.5f",
                        key=f"single_v{i}"
                    )

        submitted = st.form_submit_button(
            "Analyse Transaction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:

            row = {
                "Time": time_value,
                **v_values,
                "Amount": amount
            }

            input_df = pd.DataFrame([row])[feature_names]

            probability = float(
                pipeline.predict_proba(input_df)[0, 1]
            )

            prediction = int(probability >= threshold)

            st.divider()
            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Estimated Fraud Probability",
                    f"{probability:.2%}"
                )

            with col2:
                st.metric(
                    "Prediction",
                    "Potential Fraud" if prediction == 1
                    else "Likely Legitimate"
                )

            if prediction == 1:

                st.error(
                    "Potential fraud: the transaction crossed "
                    "the model's demonstration threshold."
                )

            else:

                st.success(
                    "Likely legitimate: the transaction did not "
                    "cross the model's demonstration threshold."
                )

            st.caption(
                "A model prediction is uncertain and is not proof "
                "that a transaction is fraudulent."
            )

        except Exception as exc:

            st.error(f"Prediction error: {exc}")


# ==================================================
# TAB 2: BATCH CSV PREDICTION
# ==================================================

with tab2:

    st.subheader("Batch Transaction Analysis")

    st.write(
        "Upload a CSV file containing the same feature columns "
        "used during model training. The Class column is optional."
    )

    uploaded = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        key="batch_csv"
    )

    if uploaded is not None:

        st.success(
            f"File uploaded successfully: {uploaded.name}"
        )

        try:

            batch = pd.read_csv(uploaded)

            st.write(
                f"Transactions uploaded: {len(batch):,}"
            )

            if batch.empty:

                st.warning("The uploaded CSV is empty.")

            else:

                missing = [
                    feature
                    for feature in feature_names
                    if feature not in batch.columns
                ]

                if missing:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing)
                    )

                else:

                    # Select model features only.
                    # Extra columns such as Class are ignored.

                    X = batch[feature_names]

                    # Generate probabilities

                    probabilities = pipeline.predict_proba(X)[:, 1]

                    # Build results

                    output = batch.copy()

                    output["fraud_probability"] = probabilities

                    output["prediction"] = (
                        probabilities >= threshold
                    ).astype(int)

                    output["prediction_label"] = (
                        output["prediction"].map({
                            0: "Likely Legitimate",
                            1: "Potential Fraud"
                        })
                    )

                    st.success(
                        "Predictions generated successfully!"
                    )

                    st.divider()

                    # Results table

                    st.subheader("Transaction Prediction Results")

                    st.dataframe(
                        output,
                        use_container_width=True,
                        hide_index=True
                    )

                    # Summary

                    st.subheader("Prediction Summary")

                    total_count = len(output)

                    legitimate_count = int(
                        (output["prediction"] == 0).sum()
                    )

                    fraud_count = int(
                        (output["prediction"] == 1).sum()
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "Total Transactions",
                            f"{total_count:,}"
                        )

                    with col2:
                        st.metric(
                            "Likely Legitimate",
                            f"{legitimate_count:,}"
                        )

                    with col3:
                        st.metric(
                            "Potential Fraud",
                            f"{fraud_count:,}"
                        )

                    # Download report

                    st.divider()

                    st.subheader("Download Prediction Report")

                    csv_data = output.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Predictions CSV",
                        data=csv_data,
                        file_name="fraud_predictions.csv",
                        mime="text/csv",
                        key="download_predictions"
                    )

                    st.caption(
                        "Predictions are model estimates, "
                        "not confirmed fraud findings."
                    )

        except Exception as exc:

            st.error(
                f"Could not process the uploaded CSV: {exc}"
            )


# ==================================================
# 7. FOOTER
# ==================================================

st.divider()

st.caption(
    "Financial Fraud Detection | Educational Machine Learning Project"
)

st.caption(
    "Built using Python, Pandas, Scikit-learn and Streamlit."
)
