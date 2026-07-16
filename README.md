# 🛡️ Ethereum Fraud Detection System

## Overview

The Ethereum Fraud Detection System is a machine learning-based web application that analyzes Ethereum wallet activity and identifies potentially fraudulent or suspicious wallets.

The system combines supervised and unsupervised learning techniques:

* **XGBoost Classifier** for fraud probability prediction
* **Isolation Forest** for anomaly detection
* **Hybrid Decision Engine** for final risk assessment

The application retrieves real-time Ethereum transaction data using the Alchemy API, extracts wallet behavior features, and predicts the likelihood of fraudulent activity.

---

## Features

* Real-time Ethereum wallet analysis
* Live transaction retrieval using Alchemy API
* Fraud probability estimation using XGBoost
* Anomaly detection using Isolation Forest
* Hybrid risk assessment system
* Interactive Streamlit dashboard
* Wallet feature visualization

---

## Dataset

The model was trained using the Ethereum Fraud Detection Dataset available on Kaggle.

Dataset characteristics:

* Ethereum wallet transaction data
* Fraud and non-fraud wallet labels
* Multiple transaction-based behavioral features
* Binary classification target (`FLAG`)

Dataset Link:
https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset

---

## Machine Learning Models

### 1. XGBoost Classifier

Purpose:

* Predicts the probability that a wallet is fraudulent.

Advantages:

* High classification accuracy
* Handles nonlinear relationships
* Provides feature importance scores

---

### 2. Isolation Forest

Purpose:

* Detects unusual wallet behavior patterns.

Advantages:

* Effective anomaly detection
* Works without fraud labels
* Identifies abnormal transaction activity

---

### 3. Hybrid Detection System

Final prediction combines:

* XGBoost fraud probability
* Isolation Forest anomaly score

This improves overall robustness and helps identify suspicious wallets that may not have been seen during training.

---

## Features Used

The current real-time model uses the following wallet features:

1. Sent Transactions
2. Received Transactions
3. Total Ether Sent
4. Total Ether Received
5. Average Value Sent
6. Average Value Received
7. Unique Sent-To Addresses
8. Unique Received-From Addresses
9. Time Difference Between First and Last Transaction

---

## System Architecture

User Wallet Address
↓
Alchemy API
↓
Transaction Retrieval
↓
Feature Extraction
↓
Power Transformer
↓
Standard Scaler
↓
XGBoost Model
↓
Isolation Forest
↓
Decision Engine
↓
Streamlit Dashboard

---

## Project Structure

```text
Ethereum_Fraud_Detector/
│
├── app.py
├── utils.py
├── requirements.txt
├── README.md
│
├── saved_models/
│   ├── xgb_model.pkl
│   ├── scaler.pkl
│   ├── power_transformer.pkl
│   ├── isolation_forest.pkl
│   └── selected_features.pkl
│
└── notebooks/
```

---

## Installation

### Clone the Repository

```bash
git clone <repository_url>
cd Ethereum_Fraud_Detector
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configure Alchemy API

Open `utils.py` and add your Alchemy API Key:

```python
ALCHEMY_API_KEY = "YOUR_ALCHEMY_API_KEY"
```

---

## Run the Application

```bash
streamlit run app.py
```

The application will start locally and open in your browser.

---

## Example Output

The system provides:

* Wallet Address
* Fraud Probability (%)
* Anomaly Score
* Risk Classification
* Extracted Wallet Features
* Transaction Count

Example:

* Fraud Probability: 14.42%
* Anomaly Score: 0.071
* Decision: ⚠ Suspicious

---

## Technologies Used

* Python
* Streamlit
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* Alchemy API

---

## Future Enhancements

* Multi-chain support (Bitcoin, BNB Chain, Polygon, Arbitrum)
* Additional transaction features
* Graph-based wallet analysis
* Deep learning models
* Scam wallet database integration
* Real-time risk monitoring
* Wallet relationship visualization

---

## Author

**Chayanarka Saha**

Final Year Project / Research Project

Ethereum Fraud Detection using Machine Learning and Blockchain Analytics.
