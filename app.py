
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="CreditGuard | Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("credit_fraud_model.pkl")

artifact = load_model()
model = artifact["model"]
threshold = float(artifact["threshold"])
model_name = artifact["model_name"]

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1c 0%, #101a32 55%, #15102b 100%);
    color: #f1f5ff;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #111a30;
    border-right: 1px solid #293a5b;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1a2945, #202d4b);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #354969;
    box-shadow: 0 5px 18px rgba(0,0,0,0.18);
}

[data-testid="stMetricLabel"] {
    color: #b8c8e8 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

h1 {
    color: #ffffff !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #dce8ff !important;
}

p, label, span {
    color: #d4def2;
}

.stCaption {
    color: #9eafcc !important;
}

.stButton button, .stDownloadButton button {
    background: linear-gradient(90deg, #7657ff, #a855f7);
    color: #ffffff !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 18px;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: linear-gradient(90deg, #927bff, #c084fc);
    color: #ffffff !important;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #17243d;
    border: 1px dashed #7185b5;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #354969;
    border-radius: 12px;
}

hr {
    border-color: #344563;
}

</style>
""", unsafe_allow_html=True)

st.title("🛡️ CreditGuard")
st.markdown(
    "<p style='color:#9fb4d8;font-size:17px;'>"
    "Intelligent Credit Card Fraud Detection Dashboard"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

st.sidebar.markdown("## 🛡️ CreditGuard")
st.sidebar.success("Model Loaded Successfully")
st.sidebar.markdown(f"**Algorithm:** {model_name}")
st.sidebar.markdown(f"**Classification Threshold:** {threshold:.2f}")
st.sidebar.markdown("---")
st.sidebar.caption(
    "AI-powered transaction risk analysis. "
    "Predictions are estimates, not guarantees."
)

st.subheader("Dashboard Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("ML Algorithm", model_name)
col2.metric("Threshold", f"{threshold * 100:.0f}%")
col3.metric("Risk Categories", "3")
col4.metric("System Status", "Active")

st.divider()

st.subheader("📂 Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload your creditcard.csv file",
    type=["csv"]
)

def get_risk_level(probability):
    if probability >= 0.50:
        return "High"
    elif probability >= threshold:
        return "Medium"
    return "Low"

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded CSV file is empty.")
        else:
            if "Class" in df.columns:
                df = df.drop(columns=["Class"])

            required_columns = list(model.feature_names_in_)

            missing_columns = [
                col for col in required_columns
                if col not in df.columns
            ]

            extra_columns = [
                col for col in df.columns
                if col not in required_columns
            ]

            if missing_columns:
                st.error(f"Missing columns: {missing_columns}")

            elif extra_columns:
                st.error(f"Unexpected columns: {extra_columns}")

            else:
                data = df[required_columns].copy()
                data = data.apply(pd.to_numeric, errors="coerce")

                if data.isnull().any().any():
                    st.error(
                        "Dataset contains missing or non-numeric values."
                    )

                elif not np.isfinite(data.to_numpy()).all():
                    st.error("Dataset contains infinite values.")

                else:
                    probabilities = model.predict_proba(data)[:, 1]
                    predictions = (probabilities >= threshold).astype(int)

                    results = df.copy()

                    results["Fraud Probability (%)"] = (
                        probabilities * 100
                    ).round(2)

                    results["Prediction"] = np.where(
                        predictions == 1,
                        "Fraud",
                        "Legitimate"
                    )

                    results["Risk Level"] = [
                        get_risk_level(p) for p in probabilities
                    ]

                    total_transactions = len(results)
                    fraud_count = int((predictions == 1).sum())
                    legitimate_count = total_transactions - fraud_count
                    fraud_percentage = (
                        fraud_count / total_transactions
                    ) * 100

                    st.success("Dataset processed successfully!")

                    st.subheader("📊 Transaction Analysis")

                    c1, c2, c3, c4 = st.columns(4)

                    c1.metric(
                        "Total Transactions",
                        f"{total_transactions:,}"
                    )

                    c2.metric(
                        "Fraud Detected",
                        f"{fraud_count:,}"
                    )

                    c3.metric(
                        "Legitimate",
                        f"{legitimate_count:,}"
                    )

                    c4.metric(
                        "Fraud Detection Rate",
                        f"{fraud_percentage:.2f}%"
                    )

                    st.divider()

                    st.subheader("⚠️ Risk Distribution")

                    risk_counts = (
                        results["Risk Level"]
                        .value_counts()
                        .reindex(
                            ["High", "Medium", "Low"],
                            fill_value=0
                        )
                    )

                    r1, r2, r3 = st.columns(3)

                    r1.metric("🔴 High Risk", int(risk_counts["High"]))
                    r2.metric("🟠 Medium Risk", int(risk_counts["Medium"]))
                    r3.metric("🟢 Low Risk", int(risk_counts["Low"]))

                    st.bar_chart(risk_counts)

                    st.divider()

                    st.subheader("📋 Transaction Results")

                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Fraud Analysis Report",
                        data=csv_data,
                        file_name="creditguard_fraud_report.csv",
                        mime="text/csv"
                    )

                    st.divider()

                    st.subheader("📈 Fraud Probability Distribution")

                    st.bar_chart(
                        results["Fraud Probability (%)"]
                        .reset_index(drop=True)
                    )

    except Exception as e:
        st.error(f"An error occurred: {e}")

st.divider()

st.markdown(
    "<p style='text-align:center;color:#91a4c7;'>"
    "CreditGuard | Machine Learning Based Fraud Detection"
    "</p>",
    unsafe_allow_html=True
)

st.caption(
    "This system provides estimated fraud probabilities "
    "and should not be used as the sole basis for financial decisions."
)
