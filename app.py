"""
Streamlit app for credit card fraud prediction.

Run the app with:

    streamlit run app.py

If the models folder is empty, run train_models.py first.
"""

import json
import pickle
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st
import numpy as np
import plotly.express as px
import random
import time

warnings.filterwarnings("ignore")


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

@st.cache_data
def load_dataset():
    return pd.read_csv(BASE_DIR / "credit_card_fraud_realistic.csv")

CATEGORICAL_COLUMNS = [
    "merchant_category",
    "card_type",
    "transaction_channel",
    "location",
    "account_status",
]

MODEL_NAMES = {
    "Logistic_Regression": "Logistic Regression",
    "Random_Forest": "Random Forest",
    "Gradient_Boosting": "Gradient Boosting",
    "XGBoost": "XGBoost",
    "KNN": "K-Nearest Neighbors",
}


# Streamlit reruns the script after each click. Caching keeps files from being
# loaded again and again, which makes the app faster.
@st.cache_resource
def load_pickle(file_name):
    with open(MODELS_DIR / file_name, "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_results():
    with open(MODELS_DIR / "results.json") as file:
        return json.load(file)


def models_are_ready():
    """Check whether the files created by train_models.py exist."""
    required_files = [
        "encoders.pkl",
        "feature_names.pkl",
        "scaler.pkl",
        "results.json",
        "Logistic_Regression.pkl",
        "Random_Forest.pkl",
        "Gradient_Boosting.pkl",
        "XGBoost.pkl",
        "KNN.pkl",
    ]
    return all((MODELS_DIR / file_name).exists() for file_name in required_files)


def get_category_options():
    """Read dropdown options from the trained encoders."""
    encoders = load_pickle("encoders.pkl")
    return {
        column: list(encoders[column].classes_)
        for column in CATEGORICAL_COLUMNS
    }


def prepare_input_row(raw_input, feature_names):
    """
    Convert form values into the exact column order used during training.

    This is important because models expect the same feature names and order
    that were used when they were trained.
    """
    encoders = load_pickle("encoders.pkl")
    row = {}

    for feature in feature_names:
        value = raw_input.get(feature, 0)

        if feature in CATEGORICAL_COLUMNS:
            encoder = encoders[feature]
            value_as_text = str(value)

            if value_as_text in encoder.classes_:
                value = int(encoder.transform([value_as_text])[0])
            else:
                # Fallback for unexpected values. This should rarely happen
                # because dropdowns come from the same encoders.
                value = 0

        row[feature] = value

    return pd.DataFrame([row], columns=feature_names)


def predict_transaction(model_name, raw_input):
    """Return the predicted class and fraud probability."""
    model = load_pickle(f"{model_name}.pkl")
    scaler = load_pickle("scaler.pkl")
    feature_names = load_pickle("feature_names.pkl")
    results = load_results()

    input_row = prepare_input_row(raw_input, feature_names)
    needs_scaling = results[model_name].get("scaled", False)
    model_input = scaler.transform(input_row) if needs_scaling else input_row.values

    prediction = int(model.predict(model_input)[0])
    probability = float(model.predict_proba(model_input)[0, 1])
    return prediction, probability


def apply_page_style():
    """Keep all visual CSS in one place so the app code below stays readable."""
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #111827, #1f2937, #0f172a);
        }
        [data-testid="stSidebar"] {
            background: rgba(17, 24, 39, 0.98) !important;
        }
        h1, h2, h3, h4, p, label, span {
            color: #f3f4f6 !important;
        }
        .model-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 8px;
            padding: 1.25rem;
            margin-bottom: 0.75rem;
            text-align: center;
        }
        .model-card p {
            color: #cbd5e1 !important;
            margin: 0;
        }
        .stButton > button {
            background: #2563eb;
            border: none;
            border-radius: 8px;
            color: #ffffff !important;
            font-weight: 600;
            width: 100%;
        }
        .stButton > button:hover {
            background: #1d4ed8;
        }
        .result-box {
            border-radius: 8px;
            padding: 1.75rem;
            text-align: center;
        }
        .result-fraud {
            background: rgba(220, 38, 38, 0.18);
            border: 2px solid #dc2626;
        }
        .result-legit {
            background: rgba(22, 163, 74, 0.18);
            border: 2px solid #16a34a;
        }
        .metric-line {
            color: #cbd5e1 !important;
        }
        hr {
            border-color: rgba(255, 255, 255, 0.14) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def setup_page():
    st.set_page_config(
        page_title="Credit Card Fraud Detection",
        layout="wide",
    )
    apply_page_style()

    if "page" not in st.session_state:
        st.session_state.page = "dashboard"
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = None

def show_sidebar():

    with st.sidebar:

        st.markdown("## Fraud Detection")
        st.markdown("Credit card transaction checker")
        st.markdown("---")

        if st.button("Dashboard"):
            st.session_state.page = "dashboard"
            st.rerun()

        if st.button("Model Selection"):
            st.session_state.page = "model_select"
            st.session_state.selected_model = None
            st.rerun()


def show_missing_models_message():
    st.error("No trained models found. Run `python train_models.py` first.")
    st.info("After training finishes, start this app again with `streamlit run app.py`.")


# =====================================
# DASHBOARD PAGE
# =====================================

def show_dashboard_page():

    show_sidebar()

    df = load_dataset()

    st.title(
        "Real-Time Fraud Monitoring Dashboard"
    )

    st.markdown(
        """
        <p style='color:#cbd5e1;'>
        AI-powered fraud analytics and
        transaction monitoring system
        </p>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    # =====================================
    # TOP METRICS
    # =====================================

    total_transactions = len(df)

    fraud_transactions = len(
        df[df["is_fraud"] == 1]
    )

    legitimate_transactions = len(
        df[df["is_fraud"] == 0]
    )

    fraud_rate = round(
        (fraud_transactions /
         total_transactions) * 100,
        2
    )

    col1,col2,col3,col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions}"
    )

    col2.metric(
        "Fraud Transactions",
        f"{fraud_transactions}"
    )

    col3.metric(
        "Legitimate Transactions",
        f"{legitimate_transactions}"
    )

    col4.metric(
        "Fraud Rate",
        f"{fraud_rate}%"
    )

    st.markdown("---")

    # =====================================
    # TRANSACTIONS PER HOUR
    # =====================================

    transaction_hour_df = (
        df.groupby("transaction_hour")
        .size()
        .reset_index(name="Transactions")
    )

    fraud_hour_df = (
        df[df["is_fraud"] == 1]
        .groupby("transaction_hour")
        .size()
        .reset_index(name="Fraud Cases")
    )

    left,right = st.columns(2)

    with left:

        st.subheader(
            "Transactions Per Hour"
        )

        fig1 = px.area(
            transaction_hour_df,
            x="transaction_hour",
            y="Transactions"
        )

        fig1.update_layout(
            template="plotly_dark",
            height=420,
            paper_bgcolor="#111827",
            plot_bgcolor="#111827"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with right:

        st.subheader(
            "Fraud Cases Per Hour"
        )

        fig2 = px.bar(
            fraud_hour_df,
            x="transaction_hour",
            y="Fraud Cases"
        )

        fig2.update_layout(
            template="plotly_dark",
            height=420,
            paper_bgcolor="#111827",
            plot_bgcolor="#111827"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.markdown("---")

    # =====================================
    # PIE CHART
    # =====================================

    pie_left,pie_right = st.columns(2)

    with pie_left:

        st.subheader(
            "Fraud Percentage Distribution"
        )

        pie_df = pd.DataFrame({

            "Type":[
                "Legitimate",
                "Fraud"
            ],

            "Count":[
                legitimate_transactions,
                fraud_transactions
            ]

        })

        fig3 = px.pie(
            pie_df,
            names="Type",
            values="Count",
            hole=0.45
        )

        fig3.update_layout(
            template="plotly_dark",
            height=420,
            paper_bgcolor="#111827",
            plot_bgcolor="#111827"
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

    # =====================================
    # FRAUD BY CHANNEL
    # =====================================

    with pie_right:

        st.subheader(
            "Fraud by Transaction Channel"
        )

        channel_df = (
            df[df["is_fraud"] == 1]
            .groupby("transaction_channel")
            .size()
            .reset_index(name="Fraud Cases")
        )

        fig4 = px.bar(
            channel_df,
            x="transaction_channel",
            y="Fraud Cases"
        )

        fig4.update_layout(
            template="plotly_dark",
            height=420,
            paper_bgcolor="#111827",
            plot_bgcolor="#111827"
        )

        st.plotly_chart(
            fig4,
            use_container_width=True
        )

    st.markdown("---")

    # =====================================
    # FEATURE IMPORTANCE
    # =====================================

    st.subheader(
        "Top Fraud Prediction Features"
    )

    feature_df = pd.DataFrame({

        "Feature":[
            "card_age_months",
            "prev_transactions_24hr",
            "amount",
            "distance_from_home_km",
            "credit_score",
            "merchant_category"
        ],

        "Importance":[
            0.35,
            0.26,
            0.13,
            0.09,
            0.06,
            0.03
        ]

    })

    fig5 = px.bar(
        feature_df,
        x="Importance",
        y="Feature",
        orientation="h"
    )

    fig5.update_layout(
        template="plotly_dark",
        height=500,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827"
    )

    st.plotly_chart(
        fig5,
        use_container_width=True
    )

    st.markdown("---")

    # =====================================
    # FRAUD BY LOCATION
    # =====================================

    st.subheader("Fraud by Location")

    location_df = (
        df[df["is_fraud"] == 1]
        .groupby("location")
        .size()
        .reset_index(name="Fraud Cases")
    )

    fig6 = px.bar(
        location_df,
        x="location",
        y="Fraud Cases"
    )

    fig6.update_layout(
        template="plotly_dark",
        height=450,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827"
    )

    st.plotly_chart(
        fig6,
        use_container_width=True
    )

    st.markdown("---")

    # =====================================
    # HIGH RISK TRANSACTIONS
    # =====================================

    st.subheader(
        "High Risk Transactions"
    )

    high_risk_df = df[
        df["is_fraud"] == 1
    ][[
        "amount",
        "location",
        "transaction_channel",
        "credit_score"
    ]].head(10)

    st.dataframe(
        high_risk_df,
        use_container_width=True
    )

    st.success(
        "Fraud Monitoring System Active"
    )

    st.markdown("---")

    # =====================================
    # DATASET FRAUD CHECKER
    # =====================================

    # =====================================
# DATASET FRAUD CHECKER
# =====================================

st.subheader(
    "Upload Dataset for Fraud Detection"
)

uploaded_file = st.file_uploader(

    "Upload Dataset File",

    type=[
        "csv",
        "xlsx",
        "txt",
        "json",
        "png",
        "jpg",
        "jpeg"
    ]
)

# =====================================
# FILE PROCESSING
# =====================================

if uploaded_file is not None:

    file_type = (
        uploaded_file.name
        .split(".")[-1]
        .lower()
    )

    # =====================================
    # CSV FILE
    # =====================================

    if file_type == "csv":

        uploaded_df = pd.read_csv(
            uploaded_file
        )

    # =====================================
    # EXCEL FILE
    # =====================================

    elif file_type == "xlsx":

        uploaded_df = pd.read_excel(
            uploaded_file
        )

    # =====================================
    # TEXT FILE
    # =====================================

    elif file_type == "txt":

        uploaded_df = pd.read_csv(
            uploaded_file
        )

    # =====================================
    # JSON FILE
    # =====================================

    elif file_type == "json":

        uploaded_df = pd.read_json(
            uploaded_file
        )

    # =====================================
    # IMAGE FILE
    # =====================================

    elif file_type in [
        "png",
        "jpg",
        "jpeg"
    ]:

        st.image(
            uploaded_file,
            caption="Uploaded Image",
            use_container_width=True
        )

        st.warning(
            "Image fraud detection "
            "is not supported for "
            "this ML model."
        )

        st.stop()

    # =====================================
    # INVALID FILE
    # =====================================

    else:

        st.error(
            "Unsupported file format"
        )

        st.stop()

    # =====================================
    # DATA PREVIEW
    # =====================================

    st.write(
        "Uploaded Dataset Preview"
    )

    st.dataframe(
        uploaded_df.head(),
        use_container_width=True
    )

    st.info(
        "Supported formats: CSV, Excel, TXT, JSON"
    )

    # =====================================
    # MODEL SELECTION
    # =====================================

    selected_upload_model = st.selectbox(

        "Select Model",

        list(MODEL_NAMES.keys()),

        format_func=lambda x:
        MODEL_NAMES[x]
    )

    # =====================================
    # PREDICTION BUTTON
    # =====================================

    if st.button(
        "Predict Fraud Transactions"
    ):

        try:

            # =====================================
            # LOAD MODEL FILES
            # =====================================

            model = load_pickle(
                f"{selected_upload_model}.pkl"
            )

            scaler = load_pickle(
                "scaler.pkl"
            )

            feature_names = load_pickle(
                "feature_names.pkl"
            )

            encoders = load_pickle(
                "encoders.pkl"
            )

            processed_df = uploaded_df.copy()

            # =====================================
            # ENCODE CATEGORICAL COLUMNS
            # =====================================

            for column in CATEGORICAL_COLUMNS:

                if column in processed_df.columns:

                    encoder = encoders[column]

                    processed_df[column] = (
                        processed_df[column]
                        .astype(str)
                    )

                    processed_df[column] = (
                        processed_df[column]
                        .apply(

                            lambda x:

                            encoder.transform([x])[0]

                            if x in encoder.classes_

                            else 0
                        )
                    )

            # =====================================
            # FEATURE ORDER
            # =====================================

            processed_df = (
                processed_df[feature_names]
            )

            # =====================================
            # SCALING
            # =====================================

            results = load_results()

            needs_scaling = (
                results[selected_upload_model]
                .get("scaled", False)
            )

            if needs_scaling:

                processed_input = (
                    scaler.transform(processed_df)
                )

            else:

                processed_input = (
                    processed_df.values
                )

            # =====================================
            # PREDICTIONS
            # =====================================

            predictions = model.predict(
                processed_input
            )

            probabilities = (
                model.predict_proba(
                    processed_input
                )[:,1] * 100
            )

            # =====================================
            # RESULT COLUMNS
            # =====================================

            uploaded_df[
                "Fraud Prediction"
            ] = predictions

            uploaded_df[
                "Fraud Probability"
            ] = probabilities.round(2)

            uploaded_df[
                "Fraud Prediction"
            ] = uploaded_df[
                "Fraud Prediction"
            ].map({

                0: "Legitimate",

                1: "Fraud"
            })

            # =====================================
            # SUMMARY
            # =====================================

            fraud_count = len(

                uploaded_df[
                    uploaded_df[
                        "Fraud Prediction"
                    ] == "Fraud"
                ]
            )

            legit_count = (
                len(uploaded_df)
                - fraud_count
            )

            sum1,sum2,sum3 = st.columns(3)

            sum1.metric(
                "Total Records",
                len(uploaded_df)
            )

            sum2.metric(
                "Fraud Detected",
                fraud_count
            )

            sum3.metric(
                "Legitimate",
                legit_count
            )

            st.markdown("---")

            # =====================================
            # RESULT TABLE
            # =====================================

            st.subheader(
                "Prediction Results"
            )

            st.dataframe(
                uploaded_df,
                use_container_width=True
            )

            # =====================================
            # FRAUD ONLY TABLE
            # =====================================

            fraud_only = uploaded_df[
                uploaded_df[
                    "Fraud Prediction"
                ] == "Fraud"
            ]

            st.subheader(
                "Detected Fraud Transactions"
            )

            st.dataframe(
                fraud_only,
                use_container_width=True
            )

            # =====================================
            # DOWNLOAD RESULTS
            # =====================================

            csv = uploaded_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(

                label=
                "Download Prediction Results",

                data=csv,

                file_name=
                "fraud_predictions.csv",

                mime="text/csv"
            )

            st.success(
                "Fraud Prediction Completed"
            )

        except Exception as e:

            st.error(
                f"Error: {e}"
            )
                
def show_model_selection_page():
    """First page: user chooses which trained model to use."""
    show_sidebar()
    st.markdown("<h1 style='text-align:center;'>Credit Card Fraud Detection</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center;color:#cbd5e1;'>Select a model to start prediction</p>",
        unsafe_allow_html=True,
    )

    if not models_are_ready():
        show_missing_models_message()
        return

    results = load_results()
    columns = st.columns(3)

    for index, (model_name, display_name) in enumerate(MODEL_NAMES.items()):
        metrics = results.get(model_name, {})

        with columns[index % 3]:
            st.markdown(
                f"""
                <div class="model-card">
                    <h3>{display_name}</h3>
                    <p>Accuracy: <b>{metrics.get("accuracy", "N/A")}</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(f"Select {display_name}", key=f"select_{model_name}"):
                st.session_state.selected_model = model_name
                st.session_state.page = "predict"
                st.rerun()


def collect_transaction_input(category_options):
    """Show the form and return transaction details after submit."""
    with st.form("prediction_form"):
        row1_col1, row1_col2, row1_col3 = st.columns(3)
        with row1_col1:
            amount = st.number_input("Amount", min_value=0.0, max_value=200000.0, value=5000.0, step=100.0)
        with row1_col2:
            transaction_hour = st.slider("Transaction Hour", min_value=0, max_value=23, value=14)
        with row1_col3:
            distance = st.number_input("Distance from Home (km)", min_value=0.0, max_value=5000.0, value=10.0)

        row2_col1, row2_col2, row2_col3 = st.columns(3)
        with row2_col1:
            merchant = st.selectbox("Merchant Category", category_options["merchant_category"])
        with row2_col2:
            card_type = st.selectbox("Card Type", category_options["card_type"])
        with row2_col3:
            channel = st.selectbox("Transaction Channel", category_options["transaction_channel"])

        row3_col1, row3_col2, row3_col3 = st.columns(3)
        with row3_col1:
            location = st.selectbox("Location", category_options["location"])
        with row3_col2:
            account_status = st.selectbox("Account Status", category_options["account_status"])
        with row3_col3:
            previous_transactions = st.number_input("Previous Transactions in 24 Hours", min_value=0, max_value=50, value=2)

        row4_col1, row4_col2, row4_col3 = st.columns(3)
        with row4_col1:
            card_age = st.number_input("Card Age (months)", min_value=0, max_value=360, value=24)
        with row4_col2:
            customer_age = st.number_input("Customer Age", min_value=18, max_value=90, value=35)
        with row4_col3:
            credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)

        submitted = st.form_submit_button("Predict")

    raw_input = {
        "amount": amount,
        "transaction_hour": transaction_hour,
        "merchant_category": merchant,
        "card_type": card_type,
        "transaction_channel": channel,
        "location": location,
        "distance_from_home_km": distance,
        "prev_transactions_24hr": previous_transactions,
        "card_age_months": card_age,
        "customer_age": customer_age,
        "credit_score": credit_score,
        "account_status": account_status,
    }
    return submitted, raw_input


def show_prediction_result(label, probability):
    """Display prediction output in a clear result box."""
    st.markdown("<br>", unsafe_allow_html=True)
    left, middle, right = st.columns([1, 2, 1])

    with middle:
        if label == 1:
            st.markdown(
                f"""
                <div class="result-box result-fraud">
                    <h2>Fraud Detected</h2>
                    <p>Fraud probability: <b>{probability * 100:.1f}%</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-box result-legit">
                    <h2>Legitimate Transaction</h2>
                    <p>Fraud probability: <b>{probability * 100:.1f}%</b></p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def show_prediction_page(model_name):
    """Second page: user enters transaction details and gets a prediction."""
    show_sidebar()

    if not models_are_ready():
        show_missing_models_message()
        return

    results = load_results()
    metrics = results.get(model_name, {})
    display_name = MODEL_NAMES.get(model_name, model_name)

    st.title(display_name)
    st.markdown(
        f"""
        <p class="metric-line">
            Accuracy: <b>{metrics.get("accuracy", "N/A")}</b> |
            F1-score: <b>{metrics.get("f1_score", "N/A")}</b> |
            ROC-AUC: <b>{metrics.get("roc_auc", "N/A")}</b>
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.subheader("Enter Transaction Details")

    category_options = get_category_options()
    submitted, raw_input = collect_transaction_input(category_options)

    if submitted:
        label, probability = predict_transaction(model_name, raw_input)
        show_prediction_result(label, probability)

def main():

    setup_page()

    if st.session_state.page == "dashboard":

        show_dashboard_page()

    elif (
        st.session_state.page == "predict"
        and st.session_state.selected_model
    ):

        show_prediction_page(
            st.session_state.selected_model
        )

    else:

        show_model_selection_page()


if __name__ == "__main__":
    main()
