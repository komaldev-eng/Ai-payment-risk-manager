import pandas as pd
import joblib

print("=" * 60)
print("PAYMENT RISK MANAGER - TRANSACTION PREDICTION")
print("=" * 60)

# Load trained Random Forest
model = joblib.load("models/random_forest.pkl")

# Load training data only to get exact feature order
X_train = pd.read_csv("data/processed/X_train.csv")

# Example transaction
transaction = {
    "Time": 50000,
    "V1": -1.2,
    "V2": 0.8,
    "V3": 1.1,
    "V4": 2.5,
    "V5": -0.5,
    "V6": 0.3,
    "V7": -1.2,
    "V8": 0.2,
    "V9": -0.8,
    "V10": -2.1,
    "V11": 1.5,
    "V12": -2.0,
    "V13": 0.4,
    "V14": -2.5,
    "V15": 0.2,
    "V16": -1.1,
    "V17": -2.2,
    "V18": -0.5,
    "V19": 0.3,
    "V20": 0.1,
    "V21": 0.2,
    "V22": -0.1,
    "V23": 0.05,
    "V24": -0.2,
    "V25": 0.1,
    "V26": 0.05,
    "V27": 0.1,
    "V28": -0.05,
    "Amount": 500.00
}

# Convert transaction to DataFrame
transaction_df = pd.DataFrame([transaction])

# Make sure columns are in exactly the same order
transaction_df = transaction_df[X_train.columns]

# Predict fraud probability
probability = model.predict_proba(transaction_df)[0][1]

# Convert to risk score
risk_score = probability * 100

# Determine risk level and decision
if risk_score < 30:
    risk_level = "LOW"
    decision = "APPROVE"

elif risk_score < 70:
    risk_level = "MEDIUM"
    decision = "REVIEW"

else:
    risk_level = "HIGH"
    decision = "BLOCK"

print("\nTRANSACTION RESULT")
print("=" * 60)

print(f"Fraud Probability : {probability:.4f}")
print(f"Risk Score        : {risk_score:.2f}/100")
print(f"Risk Level        : {risk_level}")
print(f"Decision          : {decision}")

print("\n" + "=" * 60)