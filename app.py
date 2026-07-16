import streamlit as st
import pandas as pd

from utils import (
    analyze_wallet
)

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Ethereum Fraud Detector",
    page_icon="🛡️",
    layout="wide"
)

# ==========================================
# HEADER
# ==========================================

st.title("🛡️ Ethereum Fraud Detection System")

st.markdown(
    """
    Analyze Ethereum wallets using:

    - XGBoost Fraud Detection
    - Isolation Forest Anomaly Detection
    - Hybrid Risk Scoring
    """
)

st.divider()

# ==========================================
# WALLET INPUT
# ==========================================

wallet = st.text_input(
    "Enter Ethereum Wallet Address"
)

# ==========================================
# ANALYZE BUTTON
# ==========================================

if st.button("Analyze Wallet"):

    if wallet.strip() == "":

        st.error(
            "Please enter an Ethereum wallet address."
        )

    else:

        with st.spinner(
            "Analyzing wallet..."
        ):

            result = analyze_wallet(wallet)

        if "error" in result:

            st.error(result["error"])

        else:

            fraud_probability = (
                result["fraud_probability"] * 100
            )

            anomaly_score = (
                result["anomaly_score"]
            )

            decision = (
                result["decision"]
            )

            tx_count = (
                result["transaction_count"]
            )

            features = (
                result["features"]
            )

            # ==================================
            # METRICS
            # ==================================

            st.success(
                "Analysis Complete"
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Fraud Probability",
                    f"{fraud_probability:.2f}%"
                )

            with col2:

                st.metric(
                    "Anomaly Score",
                    f"{anomaly_score:.4f}"
                )

            with col3:

                st.metric(
                    "Transactions Found",
                    tx_count
                )

            st.divider()

            # ==================================
            # DECISION
            # ==================================

            st.subheader(
                "Final Risk Assessment"
            )

            if "HIGH FRAUD" in decision:

                st.error(decision)

            elif "SUSPICIOUS" in decision:

                st.warning(decision)

            else:

                st.success(decision)

            st.divider()

            # ==================================
            # FEATURES
            # ==================================

            st.subheader(
                "Extracted Wallet Features"
            )

            feature_df = pd.DataFrame(
                [features]
            )

            st.dataframe(
                feature_df,
                use_container_width=True
            )

            st.divider()

            # ==================================
            # RAW DATA
            # ==================================

            with st.expander(
                "Show Extracted Features (Raw)"
            ):

                st.json(features)