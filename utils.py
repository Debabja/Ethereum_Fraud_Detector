import pickle
import requests
import pandas as pd
import numpy as np
from datetime import datetime


# ==========================================
# LOAD MODELS
# ==========================================

def load_models():

    xgb_model = pickle.load(
        open("saved_models/xgb_model.pkl", "rb")
    )

    scaler = pickle.load(
        open("saved_models/scaler.pkl", "rb")
    )

    pt = pickle.load(
        open("saved_models/power_transformer.pkl", "rb")
    )

    iso = pickle.load(
        open("saved_models/isolation_forest.pkl", "rb")
    )

    selected_features = pickle.load(
        open("saved_models/selected_features.pkl", "rb")
    )

    return (
        xgb_model,
        scaler,
        pt,
        iso,
        selected_features
    )


# ==========================================
# LOAD EVERYTHING ONCE
# ==========================================

(
    xgb_model,
    scaler,
    pt,
    iso,
    selected_features
) = load_models()


# ==========================================
# ALCHEMY CONFIG
# ==========================================

import os

ALCHEMY_API_KEY = os.getenv("ALCHEMY_API_KEY")

ALCHEMY_URL = (
    f"https://eth-mainnet.g.alchemy.com/v2/{ALCHEMY_API_KEY}"
)


# ==========================================
# TEST CONNECTION
# ==========================================

def test_connection():

    payload = {
        "id": 1,
        "jsonrpc": "2.0",
        "method": "eth_blockNumber"
    }

    response = requests.post(
        ALCHEMY_URL,
        json=payload
    )

    return response.json()


# ==========================================
# GET TRANSACTIONS
# ==========================================

def get_transactions(wallet_address):

    transfers = []

    try:

        # Incoming transfers
        payload_in = {
            "id": 1,
            "jsonrpc": "2.0",
            "method": "alchemy_getAssetTransfers",
            "params": [{
                "fromBlock": "0x0",
                "toBlock": "latest",
                "toAddress": wallet_address,
                "category": [
                    "external"
                ],
                "withMetadata": True
            }]
        }

        # Outgoing transfers
        payload_out = {
            "id": 1,
            "jsonrpc": "2.0",
            "method": "alchemy_getAssetTransfers",
            "params": [{
                "fromBlock": "0x0",
                "toBlock": "latest",
                "fromAddress": wallet_address,
                "category": [
                    "external"
                ],
                "withMetadata": True
            }]
        }

        incoming = requests.post(
            ALCHEMY_URL,
            json=payload_in
        ).json()

        outgoing = requests.post(
            ALCHEMY_URL,
            json=payload_out
        ).json()

        transfers.extend(
            incoming.get("result", {}).get("transfers", [])
        )

        transfers.extend(
            outgoing.get("result", {}).get("transfers", [])
        )

        # Remove duplicates
        seen = set()
        unique_transfers = []

        for tx in transfers:

            tx_hash = tx.get("hash")

            if tx_hash not in seen:

                seen.add(tx_hash)
                unique_transfers.append(tx)

        # Limit to most recent 1000
        unique_transfers = unique_transfers[:1000]

        return unique_transfers

    except Exception as e:

        print("Transaction fetch error:", e)
        return []


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(transactions, wallet_address):

    if not transactions:
        print("No transactions found")
        return None

    sent = []
    received = []
    timestamps = []

    unique_sent_to = set()
    unique_received_from = set()

    for i, tx in enumerate(transactions):

        try:

            value = tx.get("value", 0)

            if value is None:
                value = 0

            value = float(value)

            # Skip invalid values
            if value < 0:
                continue

            # Remove absurd token-style values
            if value > 100000:
                continue

            metadata = tx.get("metadata", {})

            timestamp_str = metadata.get("blockTimestamp")

            if timestamp_str is None:
                continue

            timestamp = datetime.fromisoformat(
                timestamp_str.replace("Z", "")
            ).timestamp()

            from_addr = str(
                tx.get("from", "")
            ).lower()

            to_addr = str(
                tx.get("to", "")
            ).lower()

            timestamps.append(timestamp)

            if from_addr == wallet_address.lower():

                sent.append(value)
                unique_sent_to.add(to_addr)

            if to_addr == wallet_address.lower():

                received.append(value)
                unique_received_from.add(from_addr)

        except Exception as e:

            print("Feature extraction error:", e)

    if len(timestamps) == 0:
        print("No valid timestamps found")
        return None

    features = {

        "Sent tnx": len(sent),

        "Received Tnx": len(received),

        "total Ether sent":
            float(np.sum(sent)) if len(sent) else 0,

        "total ether received":
            float(np.sum(received)) if len(received) else 0,

        "avg val sent":
            float(np.mean(sent)) if len(sent) else 0,

        "avg val received":
            float(np.mean(received)) if len(received) else 0,

        "Unique Sent To Addresses":
            len(unique_sent_to),

        "Unique Received From Addresses":
            len(unique_received_from),

        "Time Diff between first and last (Mins)": (
            (max(timestamps) - min(timestamps)) / 60
            if timestamps else 0
        )
    }

    return features

# ==========================================
# MODEL PREDICTION
# ==========================================

def hybrid_fraud_detection(sample):

    sample_pt = pt.transform(sample)

    sample_scaled = scaler.transform(sample_pt)

    xgb_score = (
        xgb_model
        .predict_proba(sample_scaled)[:, 1][0]
    )

    anomaly_score = (
        -iso.decision_function(sample_scaled)[0]
    )

    return xgb_score, anomaly_score


# ==========================================
# FINAL DECISION
# ==========================================

def final_decision(xgb_score, anomaly_score):

    fraud_percent = xgb_score * 100

    if fraud_percent >= 30:
        return "🚨 HIGH FRAUD RISK"

    elif fraud_percent >= 5:
        return "⚠ SUSPICIOUS"

    else:
        return "✅ NORMAL"


# ==========================================
# COMPLETE PIPELINE
# ==========================================

def analyze_wallet(wallet_address):

    tx_data = get_transactions(wallet_address)

    features = extract_features(
        tx_data,
        wallet_address
    )

    if features is None:

        return {
            "error":
            "Feature extraction failed"
        }

    df_input = pd.DataFrame([features])

    for col in selected_features:

        if col not in df_input.columns:

            df_input[col] = 0

    df_input = df_input[selected_features]

    xgb_score, anomaly_score = (
        hybrid_fraud_detection(df_input)
    )

    decision = final_decision(
        xgb_score,
        anomaly_score
    )

    return {

        "fraud_probability":
            float(xgb_score),

        "anomaly_score":
            float(anomaly_score),

        "decision":
            decision,

        "features":
            features,

        "transaction_count":
            len(tx_data)
    }